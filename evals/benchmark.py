"""Multi-run accuracy, consistency, and model benchmark for Contract Copilot.

Usage:
  # Offline smoke test (rules baseline only)
  python -m evals.benchmark --models demo --runs 2

  # Full Step 3 head-to-head on synthetic eval set (3 runs per model)
  python -m evals.benchmark --models demo,gpt-oss,llama --runs 3

  # Step 2 + Step 3 on a real local lease (zero contract text saved in report)
  python -m evals.benchmark --models gpt-oss,llama --runs 3 --skip-dataset \
      --extra-doc /path/to/lease.pdf --role tenant

Privacy guarantee:
  Reports and JSON outputs contain only clause IDs (e.g. C14), categories,
  risk ratings, confidence scores, routes, and timing/error counts.
  No contract text, quotes, or original filenames of --extra-doc are stored.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from copilot.analyze import Review, analyze  # noqa: E402
from copilot.llm import Provider  # noqa: E402
from copilot.parsing import extract_text  # noqa: E402
from copilot.taxonomy import ROLES  # noqa: E402

try:
    from dotenv import load_dotenv

    load_dotenv(ROOT.parent / ".env")
except ImportError:
    pass

MODEL_ALIASES: dict[str, str] = {
    "demo": "demo",
    "gpt-oss": "@cf/openai/gpt-oss-120b",
    "llama": "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
}

ROUTE_PRIORITY = {"lawyer": 3, "review": 2, "info": 1, "none": 0}


class MeteredProvider(Provider):
    """Wraps a Provider to record call counts, errors, and cumulative latency."""

    def __init__(self, base: Provider):
        super().__init__(base.name, base.base_url, base.api_key, base.model, base.privacy_note)
        self._base = base
        self._lock = threading.Lock()
        self.calls = 0
        self.errors = 0
        self.call_seconds = 0.0

    def chat(self, system: str, user: str, timeout: int = 90, retries: int = 1) -> str:
        t0 = time.monotonic()
        try:
            out = self._base.chat(system, user, timeout=timeout, retries=retries)
            dt = time.monotonic() - t0
            with self._lock:
                self.calls += 1
                self.call_seconds += dt
            return out
        except Exception:
            dt = time.monotonic() - t0
            with self._lock:
                self.calls += 1
                self.errors += 1
                self.call_seconds += dt
            raise


def resolve_model_spec(spec: str) -> str:
    s = spec.strip()
    return MODEL_ALIASES.get(s.lower(), s)


def build_cloudflare_provider(model_id: str) -> Provider:
    account = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
    token = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
    if not account or not token:
        raise RuntimeError(
            f"Model '{model_id}' requires CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN "
            "(put them in .env or export them in your shell)."
        )
    return Provider(
        name="cloudflare",
        base_url=f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1",
        api_key=token,
        model=model_id,
        privacy_note="Cloudflare Workers AI: not used for training.",
    )


def _clause_for(review: Review, snippet: str) -> str | None:
    s = snippet.lower()
    for c in review.clauses:
        if s in review.redaction.restore(c.text).lower():
            return c.id
    return None


def _clause_num(cid: str) -> int:
    try:
        return int(cid[1:])
    except (ValueError, IndexError):
        return 10**9


def _primary_clause_snapshot(review: Review) -> dict[str, dict]:
    """Map each flagged clause_id to its highest-severity flag metadata (no text/quotes)."""
    by_clause: dict[str, list[dict]] = {}
    for f in review.flags:
        by_clause.setdefault(f["clause_id"], []).append(f)

    snap: dict[str, dict] = {}
    for cid, fs in by_clause.items():
        best = max(
            fs,
            key=lambda f: (
                ROUTE_PRIORITY.get(f["route"], 0),
                {"high": 3, "medium": 2, "low": 1}.get(f["risk"], 0),
            ),
        )
        snap[cid] = {
            "route": best["route"],
            "risk": best["risk"],
            "category": best["category"],
            "confidence": best.get("confidence"),
            "source": best.get("source", "model"),
            "verified": bool(best.get("verified", True)),
            "ai_failed": bool(best.get("ai_failed", False)),
            "flag_count": len(fs),
        }
    return snap


def score_review(case: dict, review: Review, elapsed_sec: float,
                 llm_calls: int = 0, llm_errors: int = 0) -> dict:
    """Compute privacy-safe accuracy + operational metrics for one Review."""
    flagged: dict[str, list[dict]] = {}
    for f in review.flags:
        flagged.setdefault(f["clause_id"], []).append(f)

    ai_flags = [f for f in review.flags if f.get("source") in ("model", "model+rules")]
    verified_ai = sum(1 for f in ai_flags if f.get("verified"))
    rules_only = sum(1 for f in review.flags if f.get("source") == "rules")
    ai_failed_flags = sum(1 for f in review.flags if f.get("ai_failed"))
    lawyer_ids = sorted({f["clause_id"] for f in review.by_route("lawyer")}, key=_clause_num)

    res: dict = {
        "name": case["name"],
        "labeled": bool(case.get("labeled", True)),
        "provider": review.provider,
        "model": review.model,
        "clauses": len(review.clauses),
        "n_flags": len(review.flags),
        "flagged_clauses": len(flagged),
        "lawyer": len(review.by_route("lawyer")),
        "review": len(review.by_route("review")),
        "info": len(review.by_route("info")),
        "human": len(review.by_route("review")) + len(review.by_route("lawyer")),
        "lawyer_clause_ids": lawyer_ids,
        "ai_flags": len(ai_flags),
        "verified_ai": verified_ai,
        "rules_only": rules_only,
        "ai_failed_flags": ai_failed_flags,
        "warnings": list(review.warnings),
        "had_timeout_or_error": any(
            ("took too long" in w or "couldn't analyze" in w) for w in review.warnings
        ),
        "elapsed_sec": round(elapsed_sec, 2),
        "llm_calls": llm_calls,
        "llm_errors": llm_errors,
        "clause_snapshot": _primary_clause_snapshot(review),
    }

    if not res["labeled"]:
        return res

    misses, hs_missed, false_alarms, overflagged = [], [], [], []
    exp_ids, cat_hits, clause_hits, hs_total = set(), 0, 0, 0
    for e in case.get("expected", []):
        cid = _clause_for(review, e["clause_contains"])
        if cid is None:
            raise ValueError(f"{case['name']}: snippet not found: {e['clause_contains']}")
        exp_ids.add(cid)
        fs = flagged.get(cid, [])
        if fs:
            clause_hits += 1
        if any(f["category"] == e["category"] for f in fs):
            cat_hits += 1
        elif fs:
            misses.append(f"{cid} flagged as {fs[0]['category']}, expected {e['category']}")
        else:
            misses.append(f"{cid} not flagged (expected {e['category']})")
        if e.get("high_stakes"):
            hs_total += 1
            if not any(f["route"] in ("review", "lawyer") for f in fs):
                hs_missed.append(f"{cid} {e['category']}")

    opt_ids = set()
    for o in case.get("optional", []):
        cid = _clause_for(review, o["clause_contains"])
        if cid is not None:
            opt_ids.add(cid)
            if any(f["risk"] == "high" for f in flagged.get(cid, [])):
                overflagged.append(f"{cid} {o['category']} rated high risk")

    benign_ids = {_clause_for(review, b) for b in case.get("benign", [])} - {None}
    for cid in sorted(benign_ids & set(flagged), key=_clause_num):
        false_alarms.append(f"{cid} {flagged[cid][0]['category']}")

    true_flagged = len(set(flagged) & (exp_ids | opt_ids))
    res.update(
        expected=len(case.get("expected", [])),
        clause_hits=clause_hits,
        cat_hits=cat_hits,
        hs_total=hs_total,
        hs_missed=hs_missed,
        misses=misses,
        false_alarms=false_alarms,
        overflagged=overflagged,
        benign=len(benign_ids),
        true_flagged=true_flagged,
    )
    return res


def _infer_flip_cause(snapshots: list[dict | None]) -> str:
    present = [s for s in snapshots if s is not None]
    if any(s["ai_failed"] for s in present) and not all(s["ai_failed"] for s in present):
        return "timeout / AI call failed on some runs"
    if len(present) < len(snapshots):
        return "detection flip (flagged vs. unflagged)"
    if len({s["verified"] for s in present}) > 1:
        return "quote verification flip"
    risks = sorted({s["risk"] for s in present})
    if len(risks) > 1:
        return f"risk rating flip ({'/'.join(risks)})"
    cats = sorted({s["category"] for s in present})
    if len(cats) > 1:
        return f"category flip ({'/'.join(cats)})"
    confs = [s["confidence"] for s in present if s["confidence"] is not None]
    if confs and min(confs) < 0.6 <= max(confs):
        return f"confidence crossed 0.60 ({min(confs):.2f}–{max(confs):.2f})"
    sources = sorted({s["source"] for s in present})
    if len(sources) > 1:
        return f"source flip ({'/'.join(sources)})"
    return "routing difference"


def _fmt_snap(s: dict | None) -> str:
    if s is None:
        return "—"
    conf = f"{s['confidence']:.2f}" if s["confidence"] is not None else "n/a"
    tag = " [ai_failed]" if s["ai_failed"] else ""
    return f"{s['route']} ({s['risk']}, {conf}, {s['category']}{tag})"


def _pairwise_jaccard(sets: list[set[str]]) -> float:
    if len(sets) < 2:
        return 1.0
    scores = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            union = sets[i] | sets[j]
            scores.append(1.0 if not union else len(sets[i] & sets[j]) / len(union))
    return statistics.mean(scores)


def analyze_consistency(runs: list[dict]) -> dict:
    """Measure run-to-run stability for one (model, contract) across N runs."""
    lawyer_sets = [set(r["lawyer_clause_ids"]) for r in runs]
    lawyer_counts = [len(s) for s in lawyer_sets]
    all_clauses = sorted(
        {cid for r in runs for cid in r["clause_snapshot"]},
        key=_clause_num,
    )

    stable_clauses = 0
    unstable = []
    for cid in all_clauses:
        snaps = [r["clause_snapshot"].get(cid) for r in runs]
        routes = [s["route"] if s else "none" for s in snaps]
        if len(set(routes)) == 1:
            stable_clauses += 1
        else:
            unstable.append({
                "clause_id": cid,
                "routes": routes,
                "lawyer_flipped": ("lawyer" in routes and not all(rt == "lawyer" for rt in routes)),
                "cause": _infer_flip_cause(snaps),
                "per_run": [_fmt_snap(s) for s in snaps],
            })

    return {
        "n_runs": len(runs),
        "lawyer_counts": lawyer_counts,
        "lawyer_min": min(lawyer_counts) if lawyer_counts else 0,
        "lawyer_max": max(lawyer_counts) if lawyer_counts else 0,
        "lawyer_exact_match": len({frozenset(s) for s in lawyer_sets}) <= 1,
        "lawyer_jaccard": round(_pairwise_jaccard(lawyer_sets), 4),
        "union_flagged_clauses": len(all_clauses),
        "stable_clauses": stable_clauses,
        "route_stability": round(stable_clauses / len(all_clauses), 4) if all_clauses else 1.0,
        "unstable_clauses": unstable,
        "lawyer_clause_ids_per_run": [r["lawyer_clause_ids"] for r in runs],
    }


def _pct(num: float, den: float) -> str:
    return f"{num / den:.0%}" if den else "n/a"


def summarize_model(label: str, case_runs: dict[str, list[dict]]) -> dict:
    """Aggregate accuracy, consistency, and latency across all contracts for one model."""
    all_runs = [r for runs in case_runs.values() for r in runs]
    labeled_runs_by_idx: list[list[dict]] = []
    labeled_cases = [runs for runs in case_runs.values() if runs and runs[0]["labeled"]]
    if labeled_cases:
        n_runs = len(labeled_cases[0])
        for i in range(n_runs):
            labeled_runs_by_idx.append([runs[i] for runs in labeled_cases])

    per_run_hs_missed, per_run_clause_rec, per_run_cat_rec, per_run_prec, per_run_fa = [], [], [], [], []
    hs_total_once, benign_total_once = 0, 0
    for grp in labeled_runs_by_idx:
        hs_m = sum(len(r["hs_missed"]) for r in grp)
        hs_t = sum(r["hs_total"] for r in grp)
        exp = sum(r["expected"] for r in grp)
        ch = sum(r["clause_hits"] for r in grp)
        cath = sum(r["cat_hits"] for r in grp)
        tf = sum(r["true_flagged"] for r in grp)
        fc = sum(r["flagged_clauses"] for r in grp)
        fa = sum(len(r["false_alarms"]) for r in grp)
        ben = sum(r["benign"] for r in grp)
        hs_total_once, benign_total_once = hs_t, ben
        per_run_hs_missed.append(hs_m)
        per_run_clause_rec.append(ch / exp if exp else 1.0)
        per_run_cat_rec.append(cath / exp if exp else 1.0)
        per_run_prec.append(tf / fc if fc else 1.0)
        per_run_fa.append(fa)

    consistencies = {name: analyze_consistency(runs) for name, runs in case_runs.items()}
    ai_total = sum(r["ai_flags"] for r in all_runs)
    ai_verified = sum(r["verified_ai"] for r in all_runs)
    lawyer_per_run = [
        sum(runs[i]["lawyer"] for runs in case_runs.values())
        for i in range(len(next(iter(case_runs.values()))))
    ]

    return {
        "label": label,
        "provider": all_runs[0]["provider"] if all_runs else "",
        "model": all_runs[0]["model"] if all_runs else "",
        "has_labeled": bool(labeled_cases),
        "hs_missed_worst": max(per_run_hs_missed) if per_run_hs_missed else None,
        "hs_total": hs_total_once,
        "clause_recall_mean": statistics.mean(per_run_clause_rec) if per_run_clause_rec else None,
        "clause_recall_min": min(per_run_clause_rec) if per_run_clause_rec else None,
        "cat_recall_mean": statistics.mean(per_run_cat_rec) if per_run_cat_rec else None,
        "precision_mean": statistics.mean(per_run_prec) if per_run_prec else None,
        "fa_mean": statistics.mean(per_run_fa) if per_run_fa else None,
        "benign_total": benign_total_once,
        "quote_verified_rate": (ai_verified / ai_total) if ai_total else None,
        "rules_only_total": sum(r["rules_only"] for r in all_runs),
        "route_stability_mean": statistics.mean(c["route_stability"] for c in consistencies.values()),
        "lawyer_jaccard_mean": statistics.mean(c["lawyer_jaccard"] for c in consistencies.values()),
        "lawyer_min": min(lawyer_per_run) if lawyer_per_run else 0,
        "lawyer_max": max(lawyer_per_run) if lawyer_per_run else 0,
        "avg_sec_per_contract": round(statistics.mean(r["elapsed_sec"] for r in all_runs), 2),
        "total_llm_calls": sum(r["llm_calls"] for r in all_runs),
        "timeout_or_error_runs": sum(1 for r in all_runs if r["had_timeout_or_error"]),
        "total_runs": len(all_runs),
        "consistencies": consistencies,
    }


def render_report(summaries: list[dict], all_results: dict[str, dict[str, list[dict]]],
                  n_runs: int, contract_names: list[str]) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        f"# Benchmark & consistency report: {now}",
        "",
        f"Models tested: {len(summaries)}  |  Contracts: {len(contract_names)}  |  Runs per contract: {n_runs}",
        "",
        "> Privacy note: This report records only clause IDs, categories, risk ratings, confidence scores, routes, and timings. No contract text or quotes are stored.",
        "",
        "## 1. Model comparison",
        "",
    ]

    has_labeled = any(s["has_labeled"] for s in summaries)
    if has_labeled:
        lines.extend([
            "| Model | Missed High-Stakes (worst) | Clause Recall (mean / min) | Category Recall | Precision | False Alarms | Quotes Verified | Route Stability | Lawyer Jaccard | Lawyer Flags (range) | Avg Sec / Contract | Timeouts / Warnings |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ])
        for s in summaries:
            hs = f"{s['hs_missed_worst']} of {s['hs_total']}" if s["has_labeled"] else "n/a"
            crec = (
                f"{s['clause_recall_mean']:.0%} / {s['clause_recall_min']:.0%}"
                if s["clause_recall_mean"] is not None else "n/a"
            )
            catr = f"{s['cat_recall_mean']:.0%}" if s["cat_recall_mean"] is not None else "n/a"
            prec = f"{s['precision_mean']:.0%}" if s["precision_mean"] is not None else "n/a"
            fa = f"{s['fa_mean']:.1f} of {s['benign_total']}" if s["fa_mean"] is not None else "n/a"
            qv = f"{s['quote_verified_rate']:.0%}" if s["quote_verified_rate"] is not None else "n/a"
            stab = f"{s['route_stability_mean']:.0%}" if n_runs >= 2 else "n/a (1 run)"
            jac = f"{s['lawyer_jaccard_mean']:.2f}" if n_runs >= 2 else "n/a"
            lrange = (
                f"{s['lawyer_min']}"
                if s["lawyer_min"] == s["lawyer_max"]
                else f"{s['lawyer_min']}–{s['lawyer_max']}"
            )
            warn = f"{s['timeout_or_error_runs']}/{s['total_runs']}"
            lines.append(
                f"| `{s['label']}` | {hs} | {crec} | {catr} | {prec} | {fa} | {qv} | {stab} | {jac} | {lrange} | {s['avg_sec_per_contract']:.1f}s | {warn} |"
            )
    else:
        lines.extend([
            "| Model | Quotes Verified | Rules-Only Fallbacks | Route Stability | Lawyer Jaccard | Lawyer Flags (range) | Avg Sec / Contract | LLM Calls | Timeouts / Warnings |",
            "|---|---|---|---|---|---|---|---|---|",
        ])
        for s in summaries:
            qv = f"{s['quote_verified_rate']:.0%}" if s["quote_verified_rate"] is not None else "n/a"
            stab = f"{s['route_stability_mean']:.0%}" if n_runs >= 2 else "n/a (1 run)"
            jac = f"{s['lawyer_jaccard_mean']:.2f}" if n_runs >= 2 else "n/a"
            lrange = (
                f"{s['lawyer_min']}"
                if s["lawyer_min"] == s["lawyer_max"]
                else f"{s['lawyer_min']}–{s['lawyer_max']}"
            )
            warn = f"{s['timeout_or_error_runs']}/{s['total_runs']}"
            lines.append(
                f"| `{s['label']}` | {qv} | {s['rules_only_total']} | {stab} | {jac} | {lrange} | {s['avg_sec_per_contract']:.1f}s | {s['total_llm_calls']} | {warn} |"
            )

    lines.extend(["", "## 2. Consistency & lawyer-handoff stability", ""])
    for cname in contract_names:
        lines.append(f"### {cname}")
        lines.append("")
        for s in summaries:
            lbl = s["label"]
            runs = all_results[lbl][cname]
            cons = s["consistencies"][cname]
            counts = ", ".join(f"Run {i + 1}: {c}" for i, c in enumerate(cons["lawyer_counts"]))
            lines.append(
                f"- **`{lbl}`** ({runs[0]['clauses']} clauses, avg {statistics.mean(r['elapsed_sec'] for r in runs):.1f}s): "
                f"Lawyer flags [{counts}] | Route stability **{cons['route_stability']:.0%}** | Lawyer Jaccard **{cons['lawyer_jaccard']:.2f}**"
            )
            for idx, lids in enumerate(cons["lawyer_clause_ids_per_run"]):
                lines.append(f"  - Run {idx + 1} lawyer clauses ({len(lids)}): {', '.join(lids) or '(none)'}")
            if cons["unstable_clauses"]:
                lines.append("")
                run_headers = " | ".join(f"Run {i + 1}" for i in range(n_runs))
                sep = " | ".join("---" for _ in range(n_runs))
                lines.append(f"  | Clause | Lawyer Flip? | Likely Cause | {run_headers} |")
                lines.append(f"  |---|---|---|{sep}|")
                for u in cons["unstable_clauses"]:
                    flip = "YES" if u["lawyer_flipped"] else "no"
                    cells = " | ".join(u["per_run"])
                    lines.append(f"  | {u['clause_id']} | {flip} | {u['cause']} | {cells} |")
                lines.append("")
            for idx, r in enumerate(runs):
                for w in r["warnings"]:
                    lines.append(f"  - Run {idx + 1} warning: {w}")
        lines.append("")

    if has_labeled:
        lines.extend(["## 3. Labeled accuracy details (misses & false alarms)", ""])
        for s in summaries:
            lbl = s["label"]
            lines.append(f"### `{lbl}`")
            any_issue = False
            for cname in contract_names:
                runs = all_results[lbl][cname]
                if not runs[0]["labeled"]:
                    continue
                for idx, r in enumerate(runs):
                    issues = (
                        [f"HIGH-STAKES MISSED: {x}" for x in r["hs_missed"]]
                        + [f"Miss: {x}" for x in r["misses"]]
                        + [f"False alarm: {x}" for x in r["false_alarms"]]
                        + [f"Over-flagged: {x}" for x in r["overflagged"]]
                    )
                    if issues:
                        any_issue = True
                        lines.append(f"- **{cname}** (Run {idx + 1}): " + "; ".join(issues))
            if not any_issue:
                lines.append("- No misses or false alarms recorded.")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def run_benchmark(
    cases: list[dict],
    model_specs: list[str],
    runs: int = 3,
    provider_factory=None,
    verbose: bool = True,
) -> tuple[list[dict], dict[str, dict[str, list[dict]]], str]:
    """Execute the benchmark and return (summaries, all_results, markdown_report)."""
    if not cases:
        raise ValueError("No contracts to evaluate.")
    if runs < 1:
        raise ValueError("runs must be >= 1")

    factory = provider_factory or build_cloudflare_provider
    all_results: dict[str, dict[str, list[dict]]] = {}
    summaries: list[dict] = []

    for spec in model_specs:
        model_id = resolve_model_spec(spec)
        label = spec.strip()
        all_results[label] = {}
        for case in cases:
            case_runs = []
            for run_idx in range(runs):
                if verbose:
                    print(f"[{label}] {case['name']} — run {run_idx + 1}/{runs}...", flush=True)
                t0 = time.monotonic()
                if model_id == "demo":
                    review = analyze(case["text"], role=case["role"], demo=True)
                    calls, errs = 0, 0
                else:
                    metered = MeteredProvider(factory(model_id))
                    review = analyze(case["text"], role=case["role"], providers=[metered], demo=False)
                    calls, errs = metered.calls, metered.errors
                dt = time.monotonic() - t0
                scored = score_review(case, review, elapsed_sec=dt, llm_calls=calls, llm_errors=errs)
                case_runs.append(scored)
                if verbose:
                    print(
                        f"    done in {dt:.1f}s | flags={scored['n_flags']} "
                        f"(lawyer={scored['lawyer']}, review={scored['review']}, info={scored['info']})",
                        flush=True,
                    )
            all_results[label][case["name"]] = case_runs
        summaries.append(summarize_model(label, all_results[label]))

    report = render_report(summaries, all_results, runs, [c["name"] for c in cases])
    return summaries, all_results, report


def load_cases(dataset_dir: Path, skip_dataset: bool, extra_docs: list[str], role: str) -> list[dict]:
    cases: list[dict] = []
    if not skip_dataset:
        for p in sorted(dataset_dir.glob("*.json")):
            data = json.loads(p.read_text())
            data["labeled"] = True
            cases.append(data)
    for idx, doc_path in enumerate(extra_docs, start=1):
        p = Path(doc_path).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Extra document not found: {p}")
        text = extract_text(p.name, p.read_bytes())
        # Use an anonymous label so personal filenames never enter the report.
        cases.append({
            "name": f"Real contract {idx} ({p.suffix.lower() or '.txt'}, {role})",
            "role": role,
            "text": text,
            "labeled": False,
        })
    return cases


def main() -> None:
    ap = argparse.ArgumentParser(description="Run multi-run accuracy, consistency, and model benchmarks.")
    ap.add_argument(
        "--models",
        default="demo,gpt-oss,llama",
        help="Comma-separated models: aliases (demo, gpt-oss, llama) or Cloudflare model IDs.",
    )
    ap.add_argument("--runs", type=int, default=3, help="Runs per contract per model (default: 3).")
    ap.add_argument("--dataset-dir", type=Path, default=ROOT / "dataset", help="Path to labeled JSON cases.")
    ap.add_argument("--skip-dataset", action="store_true", help="Skip synthetic dataset; run only --extra-doc.")
    ap.add_argument("--extra-doc", action="append", default=[], help="Local PDF/DOCX/TXT contract to benchmark.")
    ap.add_argument("--role", default="tenant", choices=sorted(ROLES), help="Role for --extra-doc.")
    ap.add_argument("--out", type=Path, default=None, help="Output Markdown path.")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional privacy-safe JSON summary path.")
    args = ap.parse_args()

    model_specs = [m.strip() for m in args.models.split(",") if m.strip()]
    cases = load_cases(args.dataset_dir, args.skip_dataset, args.extra_doc, args.role)
    summaries, all_results, report = run_benchmark(cases, model_specs, runs=args.runs)

    print("\n" + report)
    out_path = args.out or (ROOT / "results" / f"{datetime.now():%Y%m%d-%H%M}-benchmark.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report)
    print(f"Saved report to {out_path}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"summaries": summaries, "results": all_results}
        args.json_out.write_text(json.dumps(payload, indent=2))
        print(f"Saved JSON summary to {args.json_out}")


if __name__ == "__main__":
    main()
