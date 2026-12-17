"""Contract Copilot: the AI flags, you decide, a lawyer gets what the AI shouldn't judge.

Run:  streamlit run app.py
"""
from __future__ import annotations

import hmac
import json
import logging
import os
from pathlib import Path

import streamlit as st

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).parent / ".env")
except ImportError:
    pass

from copilot.analyze import analyze
from copilot.classifier import load_classifier
from copilot.handoff import lawyer_docx, lawyer_summary
from copilot.llm import ProviderError, available_providers
from copilot.parsing import extract_text
from copilot.store import connect, decision_stats, recent, record_decision, reviews_today, save_review
from copilot.taxonomy import CATEGORIES, ROLES

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")

st.set_page_config(page_title="Contract Copilot", page_icon="📄", layout="wide")

@st.cache_data(show_spinner=False)
def load_samples() -> dict[str, dict]:
    out = {}
    for p in sorted((Path(__file__).parent / "evals" / "dataset").glob("*.json")):
        d = json.loads(p.read_text())
        out[d["name"]] = d
    return out


SAMPLES = load_samples()
ROUTE_BADGE = {"lawyer": "🔴 Ask a lawyer", "review": "🟡 Your decision", "info": "🟢 Good to know"}
RISK_BADGE = {"high": "High risk", "medium": "Medium risk", "low": "Low risk"}

# Public-deployment guardrails (set as environment variables on the host).
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "")        # set it to hide the audit log from visitors
SESSION_LIMIT = int(os.environ.get("MAX_REVIEWS_PER_SESSION", "5"))
DAILY_LIMIT = int(os.environ.get("DAILY_REVIEW_LIMIT", "100"))  # protects your free-tier AI quota


@st.cache_data(show_spinner=False, max_entries=20)
def read_file(name: str, data: bytes) -> str:
    """Read an uploaded file once. Without this, every click re-parses the PDF, which is slow on a small server."""
    return extract_text(name, data)


@st.cache_resource
def db():
    return connect()


con = db()
ss = st.session_state
ss.setdefault("review", None)
ss.setdefault("decisions", {})
ss.setdefault("reviews_run", 0)
ss.setdefault("is_admin", not ADMIN_PASSWORD)

# ---------- Sidebar ----------
with st.sidebar:
    st.header("Contract Copilot")
    st.caption("Flags risky clauses in plain language. **Not legal advice.** You make every decision.")
    providers = available_providers()
    clf = load_classifier() if os.environ.get("USE_LOCAL_CLASSIFIER", "").strip() in ("1", "true", "yes") else None
    if providers:
        badge = " → ".join(p.name for p in providers)
        if clf is not None:
            ver = clf.meta.get("version", "v2")
            badge += f" + local ONNX ({ver})"
        st.success("AI: " + badge)
        st.caption("If the first provider hits its free limit, the next one is used.")
    else:
        st.warning("Demo mode: no AI key found. Keyword rules only. See README to add a free key.")
    page = st.radio("Page", ["Review a contract", "Audit log"], label_visibility="collapsed")
    st.caption("Built as a portfolio project. Your contract is never saved.")

# ---------- Audit log (admin only on a public deployment) ----------
if page == "Audit log":
    st.title("Audit log")
    if not ss.is_admin:
        pw = st.text_input("Admin password", type="password")
        if pw and hmac.compare_digest(pw, ADMIN_PASSWORD):
            ss.is_admin = True
            st.rerun()
        elif pw:
            st.error("Wrong password.")
        st.stop()
    st.caption("Anonymous statistics only: what kinds of clauses were flagged, where they were routed, and what people decided. No contract text is stored.")
    rows = recent(con)
    if rows:
        st.dataframe(rows, width="stretch")
    else:
        st.info("No reviews yet.")
    st.subheader("Human agreement by category")
    st.caption("'concern' = the person agreed with the flag. 'dismissed' = they disagreed. Use this to tune prompts and rules.")
    stats = decision_stats(con)
    if stats:
        st.dataframe([{"category": c, **d} for c, d in stats.items()], width="stretch")
    else:
        st.info("No decisions recorded yet.")
    st.stop()

# ---------- Step 1: input ----------
st.title("Review a contract")

limit_msg = ""
if providers and ss.reviews_run >= SESSION_LIMIT:
    limit_msg = f"You've reached the limit of {SESSION_LIMIT} reviews per visit. Reload the page later to continue."
elif providers and reviews_today(con) >= DAILY_LIMIT:
    limit_msg = "The free daily AI capacity is used up. Please come back tomorrow, or try an example in the meantime."
if limit_msg:
    st.warning(limit_msg)

PRIVACY_NOTICE = (
    "**Your contract stays private.**\n\n"
    "- We remove names, addresses, emails, phone numbers and bank or ID numbers before the text is analyzed.\n"
    "- Your contract is never saved. It's only kept while this page is open, and it's gone when you close it.\n"
    "- We keep only anonymous statistics, like how many risky clauses were found."
)
CONSENT_LABEL = (
    f"I understand this is not legal advice, and that the contract, with personal details removed, "
    f"is sent to an AI service ({providers[0].name}) for analysis."
    if providers else ""
)

# Client-side tabs switch instantly in the browser without a server round-trip.
tab_upload, tab_paste, tab_sample = st.tabs(["Upload a file", "Paste text", "Try an example"])

submitted_kind = ""
submitted_role = "tenant"
submitted_doc_name = ""
submitted_text = ""
submitted_problem = ""
submitted_consent = True

with tab_upload:
    u1, u2 = st.columns([3, 2])
    with u1:
        up = st.file_uploader("PDF, DOCX or TXT", type=["pdf", "docx", "txt"], key="upload_file")
    with u2:
        role_up = st.selectbox("I am…", list(ROLES), format_func=lambda r: ROLES[r], key="role_upload")
        st.info(PRIVACY_NOTICE, icon="🔒")
    consent_up = st.checkbox(CONSENT_LABEL, key="consent_upload") if providers else True
    if st.button(
        "Review contract", type="primary", key="rev_upload",
        disabled=(up is None) or (not consent_up) or bool(limit_msg),
    ):
        submitted_kind, submitted_role, submitted_consent = "upload", role_up, consent_up
        try:
            with st.spinner("Reading the file…"):
                submitted_doc_name, submitted_text = up.name, read_file(up.name, up.getvalue())
        except ValueError as e:
            submitted_problem = str(e)
        except Exception:
            submitted_problem = "Couldn't read this file. If it's a PDF, try saving it again as PDF or DOCX, or paste the text."

with tab_paste:
    p1, p2 = st.columns([3, 2])
    with p1:
        pasted = st.text_area("Paste the contract", height=200, key="paste_text")
    with p2:
        role_paste = st.selectbox("I am…", list(ROLES), format_func=lambda r: ROLES[r], key="role_paste")
        st.info(PRIVACY_NOTICE, icon="🔒")
    consent_paste = st.checkbox(CONSENT_LABEL, key="consent_paste") if providers else True
    if st.button(
        "Review contract", type="primary", key="rev_paste",
        disabled=(not pasted.strip()) or (not consent_paste) or bool(limit_msg),
    ):
        submitted_kind, submitted_role, submitted_consent = "paste", role_paste, consent_paste
        submitted_doc_name, submitted_text = "Pasted contract", pasted

with tab_sample:
    s1, s2 = st.columns([3, 2])
    with s1:
        sample_name = st.selectbox(
            "Example contract", list(SAMPLES), key="sample_select",
            help="Made-up contracts with typical risky clauses, so you can see how the review works "
                 "without uploading your own. They are also the test set used to measure the tool's accuracy.")
        st.caption("A made-up contract for trying the tool. No real people or companies.")
        with st.expander("Read the example contract"):
            st.text(SAMPLES[sample_name]["text"])
    with s2:
        default_role = SAMPLES[sample_name]["role"]
        role_sample = st.selectbox(
            "I am…", list(ROLES), index=list(ROLES).index(default_role),
            format_func=lambda r: ROLES[r], key=f"role_sample_{sample_name}")
        st.info(PRIVACY_NOTICE, icon="🔒")
    if st.button("Review contract", type="primary", key="rev_sample", disabled=bool(limit_msg)):
        submitted_kind, submitted_role, submitted_consent = "sample", role_sample, True
        submitted_doc_name, submitted_text = sample_name, SAMPLES[sample_name]["text"]

if submitted_kind:
    is_sample = submitted_kind == "sample"
    if submitted_problem:
        st.error(submitted_problem)
    elif not submitted_text.strip():
        st.error("Upload a contract or paste its text first." if not is_sample else "This example is empty.")
    elif not submitted_consent:
        st.error("Please tick the box confirming you understand this is not legal advice, then press Review again.")
    else:
        ss.reviews_run += 1
        bar = st.progress(0.0, text="Reviewing the contract…")

        def show_progress(done: int, total: int) -> None:
            label = (f"Reviewing the contract… {done} of {total} parts done" if done < total
                     else "Writing the overview…")
            bar.progress(done / total if total else 1.0, text=label)

        with st.spinner("This usually takes 1–2 minutes. Very long contracts can take up to 4."):
            try:
                review = analyze(submitted_text, role=submitted_role, progress=show_progress)
            except (ProviderError, ValueError) as e:
                bar.empty()
                st.error(f"Review failed: {e}")
                st.stop()
        bar.empty()
        ss.review, ss.decisions, ss.doc_name, ss.role = review, {}, submitted_doc_name, submitted_role
        # File names can contain people's names, so the audit log only keeps the kind of document.
        log_name = (f"Sample: {submitted_doc_name}" if is_sample
                    else ("Uploaded " + Path(submitted_doc_name).suffix if submitted_kind == "upload" else "Pasted text"))
        ss.review_id = save_review(con, review, log_name, submitted_role)

review = ss.review
if not review:
    st.stop()

# ---------- Step 2: results ----------
restore = review.redaction.restore
st.divider()
m = st.columns(4)
m[0].metric("Clauses read", len(review.clauses))
m[1].metric("🔴 Ask a lawyer", len(review.by_route("lawyer")))
m[2].metric("🟡 Your decision", len(review.by_route("review")))
m[3].metric("🟢 Good to know", len(review.by_route("info")))
st.markdown(f"**Overview:** {restore(review.summary)}")
st.caption(f"Analyzed by {review.provider} ({review.model}).")
for w in review.warnings:
    st.warning(w)

clause_text = {c.id: restore(c.text) for c in review.clauses}


def decide(fid: str, decision: str, note: str) -> None:
    ss.decisions[fid] = {"decision": decision, "note": note}
    record_decision(con, ss.review_id, fid, decision)


tabs = st.tabs([f"{ROUTE_BADGE[r]} ({len(review.by_route(r))})" for r in ("lawyer", "review", "info")] + ["Full contract"])
for tab, r in zip(tabs, ("lawyer", "review", "info")):
    with tab:
        items = review.by_route(r)
        if not items:
            st.write("Nothing here.")
        for f in items:
            with st.container(border=True):
                head = f"**{f['clause_id']} · {CATEGORIES[f['category']]}** · {RISK_BADGE[f['risk']]}"
                if f["confidence"] is not None:
                    head += f" · AI confidence {f['confidence']:.0%}"
                st.markdown(head)
                st.markdown(f"> {restore(f['quote'])}")
                if not f["verified"]:
                    st.warning("This quote was not found word-for-word in the contract. Read the clause below.")
                if f["explanation"]:
                    st.write(restore(f["explanation"]))
                if f["suggestion"]:
                    st.markdown(f"**You could ask:** {restore(f['suggestion'])}")
                st.caption(f"Why it's here: {f['route_reason']} · Source: {f['source']}")
                with st.expander("Show full clause"):
                    st.text(clause_text[f["clause_id"]])

                done = ss.decisions.get(f["id"])
                if r == "info":
                    continue
                if done:
                    label = {"concern": "✅ Marked as a concern", "dismissed": "Dismissed", "lawyer_question": "📝 Question added for lawyer"}
                    st.success(label[done["decision"]] + (f": {done['note']}" if done["note"] else ""))
                    continue
                note = st.text_input("Your note or question (optional)", key=f"note_{f['id']}")
                b = st.columns(3)
                if r == "lawyer":
                    b[0].button("Add to lawyer questions", key=f"lq_{f['id']}", on_click=decide, args=(f["id"], "lawyer_question", note))
                    b[1].button("I understand, not a concern", key=f"d_{f['id']}", on_click=decide, args=(f["id"], "dismissed", note))
                else:
                    b[0].button("This is a concern", key=f"c_{f['id']}", on_click=decide, args=(f["id"], "concern", note))
                    b[1].button("Not a concern", key=f"d_{f['id']}", on_click=decide, args=(f["id"], "dismissed", note))
with tabs[3]:
    flagged = {f["clause_id"] for f in review.flags}
    for c in review.clauses:
        st.markdown(("🚩 " if c.id in flagged else "") + f"**{c.id}**")
        st.text(clause_text[c.id])

# ---------- Step 3: handoff ----------
st.divider()
st.subheader("Lawyer handoff")
pending = [f for f in review.flags if f["route"] != "info" and f["id"] not in ss.decisions]
st.caption(f"{len(pending)} flags still waiting for your decision." if pending else "All flags decided.")
md = lawyer_summary(review, ss.decisions, ss.doc_name, ss.role)
st.download_button(
    "Download questions for a lawyer (Word)",
    lawyer_docx(review, ss.decisions, ss.doc_name, ss.role),
    file_name="lawyer-questions.docx",
    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    type="primary")
with st.expander("Preview"):
    st.markdown(md)
