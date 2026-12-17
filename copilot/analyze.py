"""The review pipeline: redact -> split -> rules -> model -> verify -> merge -> route."""
from __future__ import annotations

import difflib
import inspect
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from concurrent.futures import TimeoutError as FuturesTimeout
import re
from dataclasses import dataclass, field

from .clauses import Clause, split_clauses
from .classifier import ClauseClassifier, load_classifier
from .llm import DEMO, Provider, ProviderError, available_providers, chat_with_fallback, parse_json
from .policy import route
from .redact import Redaction, redact
from .rules import rule_hits
from .taxonomy import CATEGORIES, HIGH_STAKES, ROLES

log = logging.getLogger("copilot.analyze")
REVIEW_TIME_LIMIT = float(os.environ.get("REVIEW_TIME_LIMIT", "180"))  # seconds for reading all parts
CLASSIFIER_TIME_LIMIT = float(os.environ.get("CLASSIFIER_TIME_LIMIT", "45"))  # max seconds for local ONNX in augment mode
PARALLEL_CALLS = int(os.environ.get("PARALLEL_CALLS", "6"))
OVERVIEW_TIMEOUT = 45  # seconds for the final overview call
MAX_CHARS_PER_CALL = 12000  # smaller parts keep each answer well inside the output budget
RISKS = ("low", "medium", "high")

SYSTEM_PROMPT = """You review contracts for {role}. You are not a lawyer and you do not give legal advice.
Your job: catch every clause that creates meaningful risk, restrictions, or binding obligations in the categories below, and explain each in plain language. Missing a real risk is worse than flagging a borderline clause.

Rules:
- Flag any clause that triggers one of the categories below, including:
  * uncapped liability OR exceptions/carve-outs excluded from a liability cap (e.g. breaches of confidentiality, IP, or indemnity excluded from the cap) -> "uncapped_liability"
  * any non-compete or restriction on competing products, services, or business -> "non_compete"
  * any transfer, assignment, or sole-ownership grant of IP, inventions, or work product -> "ip_assignment"
  * any automatic renewal or notice window required to stop renewal -> "auto_renewal"
  * any right to terminate without cause / for convenience -> "termination"
- If a clause is mutual or relatively balanced (e.g. mutual 30-day auto-renewal or mutual termination for convenience), still flag it with "risk": "low" rather than omitting it.
- Do NOT flag purely neutral clauses that do not trigger a category (e.g. definitions, effective dates, notices, severability, general service descriptions, or standard mutual termination for uncured material breach).
- "quote" must be copied EXACTLY from the clause text (max 30 words). Never paraphrase inside "quote".
- "confidence" (0-1) is how sure you are the clause really carries this risk. Be honest; use <0.6 when the wording is ambiguous.
- "suggestion" is a short, polite change the signer could ask for.
- Placeholders like [EMAIL_1] or [NAME_1] are hidden personal data; ignore them.
- Use ONLY these category keys:
{categories}

Reply with JSON only:
{{"flags":[{{"clause_id":"C3","category":"auto_renewal","risk":"low|medium|high","confidence":0.85,"quote":"...","explanation":"...","suggestion":"..."}}],
 "summary":"ONE sentence on the biggest risk in this part, or empty if none"}}"""

OVERVIEW_PROMPT = """You write the overview shown at the top of a contract review for {role}. You are not a lawyer.
Below are notes on each part of the contract and the riskiest clauses found.
Write ONE overview of 4 to 6 short sentences in plain, calm language:
1) what kind of contract this is, 2) the 2-4 biggest risks, most serious first, 3) one sentence on what to do next.
Do not list every issue. No headings, no bullet points.
Reply with JSON only: {{"overview":"..."}}"""

MAX_OVERVIEW_SENTENCES = 8


@dataclass
class Review:
    clauses: list[Clause]
    redaction: Redaction
    flags: list[dict]
    summary: str
    provider: str
    model: str
    privacy_note: str
    warnings: list[str] = field(default_factory=list)

    def by_route(self, r: str) -> list[dict]:
        return [f for f in self.flags if f["route"] == r]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower().strip("\"'“”.")


def verify_quote(quote: str, clause_text: str) -> bool:
    """True if the quote really appears in the clause (allowing whitespace/punctuation drift)."""
    q, c = _norm(quote), _norm(clause_text)
    if not q:
        return False
    if q in c:
        return True
    m = difflib.SequenceMatcher(None, q, c, autojunk=False).find_longest_match(0, len(q), 0, len(c))
    return m.size >= 0.85 * len(q)


def _chunks(clauses: list[Clause]) -> list[list[Clause]]:
    out, cur, size = [], [], 0
    for c in clauses:
        if cur and size + len(c.text) > MAX_CHARS_PER_CALL:
            out.append(cur)
            cur, size = [], 0
        cur.append(c)
        size += len(c.text)
    if cur:
        out.append(cur)
    return out


def _clean_flag(raw: dict, clause_ids: set[str]) -> dict | None:
    cid = str(raw.get("clause_id", "")).strip()
    if cid not in clause_ids:
        return None
    cat = raw.get("category", "other")
    if cat not in CATEGORIES:
        cat = "other"
    risk = str(raw.get("risk", "medium")).lower()
    if risk not in RISKS:
        risk = "medium"
    try:
        conf = max(0.0, min(1.0, float(raw.get("confidence", 0.5))))
    except (TypeError, ValueError):
        conf = 0.5
    return {
        "clause_id": cid,
        "category": cat,
        "risk": risk,
        "confidence": conf,
        "quote": str(raw.get("quote", "")).strip(),
        "explanation": str(raw.get("explanation", "")).strip(),
        "suggestion": str(raw.get("suggestion", "")).strip(),
        "source": "model",
    }


def _sentence_with(text: str, match: str) -> str:
    for s in re.split(r"(?<=[.;:])\s+", text):
        if match.lower() in s.lower():
            return s.strip()[:300]
    return match


def _demo_flags(clauses: list[Clause], hits: list[dict]) -> tuple[list[dict], str]:
    """Rules-only analysis used when no AI key is configured (and in tests)."""
    by_id = {c.id: c for c in clauses}
    flags = []
    for h in hits:
        c = by_id[h["clause_id"]]
        cat = h["category"]
        flags.append({
            "clause_id": c.id,
            "category": cat,
            "risk": "high" if cat in HIGH_STAKES else "medium",
            "confidence": 0.7,
            "quote": _sentence_with(c.text, h["match"]),
            "explanation": f"{CATEGORIES[cat]}. (Demo mode: found by a keyword rule, not by AI.)",
            "suggestion": "Ask for this clause to be removed, limited, or made mutual.",
            "source": "model",  # in demo mode the rules play the model's part
        })
    summary = (f"Demo mode (no AI key configured): {len(flags)} clauses matched keyword rules. "
               "Add a free API key to get plain-language explanations.")
    return flags, summary


def _limit_sentences(text: str, n: int = MAX_OVERVIEW_SENTENCES) -> str:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return " ".join(parts[:n])


def _fallback_overview(flags: list[dict]) -> str:
    """Built without AI, from the flags, if the overview call fails."""
    if not flags:
        return "No risky clauses were found. That doesn't mean the contract is safe; read it carefully before signing."
    lawyer = sum(f["route"] == "lawyer" for f in flags)
    review = sum(f["route"] == "review" for f in flags)
    top, seen = [], set()
    for f in flags:  # flags are already sorted most serious first
        if f["risk"] == "high" and f["category"] not in seen and f["category"] != "other":
            seen.add(f["category"])
            top.append(CATEGORIES[f["category"]].lower())
        if len(top) == 3:
            break
    out = f"We found {len(flags)} clauses worth a look: {lawyer} to discuss with a lawyer and {review} for you to decide on."
    if top:
        out += " The most serious: " + "; ".join(top) + "."
    return out + " Start with the clauses marked \"Ask a lawyer\"."


def _overview(summaries: list[str], flags: list[dict], role: str, providers: list[Provider]) -> str:
    """One short overview for the whole contract, instead of one paragraph per part."""
    if not providers:
        return _fallback_overview(flags)
    top = [f for f in flags if f["risk"] == "high"][:12] or flags[:12]
    notes = "\n".join(f"- {s}" for s in summaries if s.strip())
    risky = "\n".join(f"- {f['category']} ({f['risk']}): {f['explanation'][:200]}" for f in top)
    user = f"Notes on each part:\n{notes or '- (none)'}\n\nRiskiest clauses:\n{risky or '- (none)'}"
    try:
        raw, _ = chat_with_fallback(OVERVIEW_PROMPT.format(role=ROLES.get(role, role)), user, providers,
                                    timeout=OVERVIEW_TIMEOUT, retries=0)
        text = str(parse_json(raw).get("overview", "")).strip()
        if text:
            return _limit_sentences(text)
    except (ProviderError, ValueError) as e:
        log.info("overview failed: %s", str(e)[:200])
    return _fallback_overview(flags)


def _classifier_flag(h: dict) -> dict:
    cat = h["category"]
    conf = h.get("confidence", 0.5)
    return {
        "clause_id": h["clause_id"],
        "category": cat,
        "risk": "high" if cat in HIGH_STAKES else "medium",
        "confidence": conf,
        "quote": h["quote"],
        "explanation": f"Local fine-tuned classifier matched ({conf:.0%}): {CATEGORIES[cat]}.",
        "suggestion": "Review this clause carefully or ask for it to be narrowed or made mutual.",
        "source": "classifier",
        "verified": True,
    }


def _run_classifier_predict(classifier, clauses: list[Clause], stop_event=None, deadline=None) -> list[dict]:
    """Call classifier.predict(), passing stop_event/deadline when supported."""
    params = inspect.signature(classifier.predict).parameters
    kw = {}
    if "stop_event" in params and stop_event is not None:
        kw["stop_event"] = stop_event
    if "deadline" in params and deadline is not None:
        kw["deadline"] = deadline
    return classifier.predict(clauses, **kw)


def analyze(text: str, role: str = "tenant", extra_terms: list[str] | None = None,
            providers: list[Provider] | None = None, demo: bool | None = None,
            progress=None, classifier: ClauseClassifier | None = None,
            classifier_mode: str | None = None, triage_min_prob: float = 0.25) -> Review:
    """progress(done, total) is called as contract parts finish, for a progress bar."""
    red = redact(text, extra_terms)
    clauses = split_clauses(red.text)
    if not clauses:
        raise ValueError("No text found in the document.")
    ids = {c.id for c in clauses}
    hits = rule_hits(clauses)
    warnings: list[str] = []
    failed: list[str] = []

    if classifier is None and os.environ.get("USE_LOCAL_CLASSIFIER", "").strip() in ("1", "true", "yes"):
        classifier = load_classifier()
    mode = (classifier_mode or os.environ.get("CLASSIFIER_MODE", "augment")).strip().lower()
    clf_hits: list[dict] = []

    providers = available_providers() if providers is None else providers
    if demo is None:
        demo = (not providers) and not (classifier is not None and mode == "only")

    if classifier is not None and mode == "only":
        clf_hits = _run_classifier_predict(classifier, clauses)
        flags = [_classifier_flag(h) for h in clf_hits]
        summary = None
        prov_name = "classifier"
        model = classifier.name
        privacy = "Local fine-tuned ONNX classifier: nothing leaves your server."
    elif demo:
        flags, summary = _demo_flags(clauses, hits)
        prov_name, model, privacy = DEMO, "keyword rules", "Demo mode: nothing leaves your computer."
    else:
        cat_lines = "\n".join(f"- {k}: {v}" for k, v in CATEGORIES.items())
        system = SYSTEM_PROMPT.format(role=ROLES.get(role, role), categories=cat_lines)
        flags, summaries, used = [], [], None
        llm_clauses = clauses
        clf_pool, clf_future, clf_stop = None, None, None
        if classifier is not None and mode == "triage":
            clf_hits = _run_classifier_predict(classifier, clauses)
            keep_ids = classifier.candidate_clause_ids(clauses, min_prob=triage_min_prob) | {
                h["clause_id"] for h in hits
            }
            llm_clauses = [c for c in clauses if c.id in keep_ids]
            log.info("triage kept %d of %d clauses for hosted AI", len(llm_clauses), len(clauses))
        elif classifier is not None and mode == "augment":
            # Run local ONNX in parallel while waiting on Cloudflare (stops when Cloudflare finishes
            # or CLASSIFIER_TIME_LIMIT is reached, so small CPUs never hang on long leases).
            clf_stop = threading.Event()
            clf_deadline = time.monotonic() + CLASSIFIER_TIME_LIMIT
            clf_pool = ThreadPoolExecutor(max_workers=1)
            clf_future = clf_pool.submit(_run_classifier_predict, classifier, clauses, clf_stop, clf_deadline)
        chunks = _chunks(llm_clauses)
        total_chars = sum(len(c.text) for c in llm_clauses)
        log.info("review: %d clauses (%d to AI), %d chars, %d parts",
                 len(clauses), len(llm_clauses), total_chars, len(chunks))

        def ask(chunk: list[Clause]):
            user = "\n\n".join(f"[{c.id}]\n{c.text}" for c in chunk)
            for attempt in range(2):  # one retry with a firmer instruction
                prompt = user if attempt == 0 else user + "\n\nReply with the JSON object only. No other text."
                try:
                    raw, prov = chat_with_fallback(system, prompt, providers)
                    return parse_json(raw), prov
                except (ProviderError, ValueError) as e:
                    log.info("part failed (attempt %d): %s", attempt + 1, str(e)[:200])
            return None, None

        if chunks:
            # Parts run in parallel, and the whole review has a time limit, so a slow or stuck
            # request can't keep the user waiting for minutes.
            deadline = time.monotonic() + REVIEW_TIME_LIMIT
            pool = ThreadPoolExecutor(max_workers=PARALLEL_CALLS)
            futures = {pool.submit(ask, ch): ch for ch in chunks}
            done_count = 0
            if progress:
                progress(0, len(chunks))
            try:
                for fut in as_completed(futures, timeout=max(1.0, deadline - time.monotonic())):
                    data, prov = fut.result()
                    done_count += 1
                    if progress:
                        progress(done_count, len(chunks))
                    if data is None:
                        failed.extend(c.id for c in futures[fut])
                        continue
                    used = used or prov
                    for f in data.get("flags", []):
                        cf = _clean_flag(f, ids) if isinstance(f, dict) else None
                        if cf:
                            flags.append(cf)
                    if data.get("summary"):
                        summaries.append((chunks.index(futures[fut]), str(data["summary"])))
            except FuturesTimeout:
                for fut, ch in futures.items():
                    if not fut.done():
                        failed.extend(c.id for c in ch)
                warnings.append("The AI took too long on part of this contract.")
                log.info("review hit the %ss time limit", REVIEW_TIME_LIMIT)
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
        if clf_future is not None and clf_stop is not None and clf_pool is not None:
            clf_stop.set()
            try:
                clf_hits = clf_future.result(timeout=5.0)
            except Exception as e:
                log.info("background local ONNX did not finish cleanly: %s", e)
            finally:
                clf_pool.shutdown(wait=False, cancel_futures=True)
        failed.sort(key=lambda cid: int(cid[1:]))
        summaries = [t for _, t in sorted(summaries)]
        if failed and len(failed) == len(llm_clauses):
            warnings.append("The AI couldn't analyze this contract, so the results below come from the "
                            "keyword safety rules only. Please try again in a few minutes.")
        elif failed:
            warnings.append(f"The AI couldn't analyze {len(failed)} of {len(clauses)} clauses "
                            f"({', '.join(failed[:8])}{'…' if len(failed) > 8 else ''}). "
                            "Those were checked by the keyword safety rules only.")
        if progress:
            progress(len(chunks), len(chunks))
        summary = None  # written after routing, from the final flags
        p0 = used or providers[0]
        prov_name, model, privacy = p0.name, p0.model, p0.privacy_note

    # Verify every quote against the clause it claims to come from.
    by_id = {c.id: c for c in clauses}
    for f in flags:
        if f.get("source") != "classifier":
            f["verified"] = verify_quote(f["quote"], by_id[f["clause_id"]].text)

    # Merge local fine-tuned classifier hits (if running in hybrid mode alongside hosted AI).
    if classifier is not None and mode != "only" and not demo:
        covered_clf = {(f["clause_id"], f["category"]) for f in flags}
        for h in clf_hits:
            key = (h["clause_id"], h["category"])
            if key in covered_clf:
                for f in flags:
                    if (f["clause_id"], f["category"]) == key and f["source"] == "model":
                        f["source"] = "model+classifier"
                continue
            flags.append(_classifier_flag(h))
            covered_clf.add(key)

    # Safety net: rule hits the model did not cover become review items.
    covered = {(f["clause_id"], f["category"]) for f in flags}
    covered_clauses = {f["clause_id"] for f in flags}
    for h in hits:
        key = (h["clause_id"], h["category"])
        if key in covered:
            for f in flags:
                if (f["clause_id"], f["category"]) == key and f["source"] == "model" and not demo:
                    f["source"] = "model+rules"
            continue
        if h["clause_id"] in covered_clauses:
            continue  # model or classifier flagged the clause under another category; good enough
        if classifier is not None and mode == "only":
            continue  # pure classifier benchmark mode should not mix in keyword rules
        flags.append({
            "clause_id": h["clause_id"], "category": h["category"], "risk": "medium", "confidence": None,
            "quote": _sentence_with(by_id[h["clause_id"]].text, h["match"]),
            "explanation": f"Safety rule matched: {CATEGORIES[h['category']].lower()}.",
            "suggestion": "", "source": "rules", "verified": True,
            "ai_failed": h["clause_id"] in failed,
        })
        covered_clauses.add(h["clause_id"])

    order = {"high": 0, "medium": 1, "low": 2}
    flags.sort(key=lambda f: (order[f["risk"]], int(f["clause_id"][1:])))
    for i, f in enumerate(flags):
        f["id"] = f"F{i + 1}"
        f["route"], f["route_reason"] = route(f)

    if summary is None:
        if classifier is not None and mode == "only":
            summary = _fallback_overview(flags)
        else:
            summary = _overview(summaries, flags, role, providers)

    return Review(clauses, red, flags, summary, prov_name, model, privacy, warnings)
