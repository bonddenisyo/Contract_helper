import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from copilot import llm  # noqa: E402
from evals.eval_cuad import _clean_clause_text, _pack_as_contract, run_cuad_eval  # noqa: E402


MINI_SLICE = {
    "source": "test-cuad",
    "created_at": "2026-12-16 20:00",
    "seed": 42,
    "per_class": 1,
    "tasks": [
        {
            "task": "cuad_non-compete",
            "category": "non_compete",
            "high_stakes": True,
            "role": "freelancer",
            "items": [
                {
                    "index": "1",
                    "document_name": "doc_a",
                    "answer": True,
                    "text": "Contractor shall not compete with Client in the software industry for two years.",
                },
                {
                    "index": "2",
                    "document_name": "doc_b",
                    "answer": False,
                    "text": "Notices under this agreement shall be delivered in writing to the addresses above.",
                },
            ],
        },
        {
            "task": "cuad_uncapped_liability",
            "category": "uncapped_liability",
            "high_stakes": True,
            "role": "small_business",
            "items": [
                {
                    "index": "3",
                    "document_name": "doc_c",
                    "answer": True,
                    "text": "Vendor's liability under this agreement shall be unlimited and without limitation as to amount.",
                },
                {
                    "index": "4",
                    "document_name": "doc_d",
                    "answer": False,
                    "text": "This agreement begins on the effective date and continues for one year.",
                },
            ],
        },
    ],
}


def test_clean_clause_text_strips_internal_newlines_and_leading_numbers():
    raw = "Section 4.2.  Party A shall\n\nnot compete\twith Party B."
    assert _clean_clause_text(raw) == "Party A shall not compete with Party B."


def test_pack_as_contract_numbers_sequentially():
    packed = _pack_as_contract(MINI_SLICE["tasks"][0]["items"])
    assert packed.startswith("1. Contractor shall not compete")
    assert "\n\n2. Notices under this agreement" in packed


def test_run_cuad_eval_demo_and_mock_model():
    class PerfectMock(llm.Provider):
        def chat(self, system, user, **kw):
            if "overview" in system:
                return json.dumps({"overview": "Test overview."})
            if "not compete" in user:
                return json.dumps({
                    "summary": "Non-compete found.",
                    "flags": [{
                        "clause_id": "C1",
                        "category": "non_compete",
                        "risk": "high",
                        "confidence": 0.95,
                        "quote": "Contractor shall not compete with Client",
                        "explanation": "Restricts future work.",
                        "suggestion": "Narrow scope.",
                    }],
                })
            return json.dumps({
                "summary": "Uncapped liability found.",
                "flags": [{
                    "clause_id": "C1",
                    "category": "uncapped_liability",
                    "risk": "high",
                    "confidence": 0.95,
                    "quote": "without limitation as to amount",
                    "explanation": "Unlimited liability.",
                    "suggestion": "Cap at fees paid.",
                }],
            })

    def factory(model_id: str) -> llm.Provider:
        return PerfectMock("cloudflare", "https://example.invalid", "k", model_id, "test")

    aggs, by_model, report = run_cuad_eval(
        MINI_SLICE, ["demo", "llama"], provider_factory=factory, verbose=False
    )
    assert len(aggs) == 2
    llama_agg = next(a for a in aggs if a["model"] == "llama")
    assert llama_agg["recall"] == 1.0
    assert llama_agg["precision"] == 1.0
    assert llama_agg["f1"] == 1.0
    assert llama_agg["hs_exact_recall"] == 1.0
    assert "`demo`" in report and "`llama`" in report


class FakeClassifier:
    name = "fake-onnx"

    def predict(self, clauses):
        hits = []
        for c in clauses:
            if "not compete" in c.text.lower():
                hits.append({
                    "clause_id": c.id,
                    "category": "non_compete",
                    "confidence": 0.94,
                    "quote": c.text[:100],
                })
            if "without limitation" in c.text.lower():
                hits.append({
                    "clause_id": c.id,
                    "category": "uncapped_liability",
                    "confidence": 0.91,
                    "quote": c.text[:100],
                })
        return hits

    def candidate_clause_ids(self, clauses, min_prob: float = 0.25):
        return {h["clause_id"] for h in self.predict(clauses)}


def test_classifier_only_and_hybrid_triage_modes():
    from copilot.analyze import analyze
    from copilot.classifier import load_classifier

    assert load_classifier(ROOT / "models" / "does_not_exist") is None

    seen_prompts = []

    class SilentProvider(llm.Provider):
        def chat(self, system, user, **kw):
            if "overview" in system:
                return json.dumps({"overview": "Short summary."})
            seen_prompts.append(user)
            return json.dumps({"summary": "None", "flags": []})

    def factory(model_id: str) -> llm.Provider:
        return SilentProvider("cloudflare", "https://example.invalid", "k", model_id, "test")

    # 1. Pure classifier mode: 0 LLM calls, catches both high-stakes clauses -> routes to lawyer
    aggs, _, _ = run_cuad_eval(
        MINI_SLICE, ["classifier", "hybrid-triage"],
        provider_factory=factory, classifier=FakeClassifier(), verbose=False
    )
    clf_agg = next(a for a in aggs if a["model"] == "classifier")
    hyb_agg = next(a for a in aggs if a["model"] == "hybrid-triage")
    assert clf_agg["recall"] == 1.0 and clf_agg["precision"] == 1.0 and clf_agg["llm_calls"] == 0
    assert hyb_agg["recall"] == 1.0 and hyb_agg["precision"] == 1.0

    # 2. Triage mode must have filtered out benign clause C2 ("Notices under this agreement...")
    assert seen_prompts and all("Notices under this agreement" not in p for p in seen_prompts)

    # 3. Direct analyze() routes high-stakes classifier hit to lawyer
    rev = analyze(
        "1. Non-Compete. Contractor shall not compete with Client.\n\n2. Notices. Written notice only.",
        role="freelancer",
        classifier=FakeClassifier(),
        classifier_mode="only",
    )
    assert rev.provider == "classifier"
    assert len(rev.by_route("lawyer")) == 1
    assert rev.by_route("lawyer")[0]["category"] == "non_compete"


def test_augment_mode_runs_classifier_in_parallel_and_stops_when_ai_finishes():
    import time as _t
    from copilot.analyze import analyze

    stopped_early = {"flag": False}

    class SlowStoppableClassifier:
        name = "slow-onnx"

        def predict(self, clauses, stop_event=None, deadline=None):
            hits = []
            for i, c in enumerate(clauses):
                if stop_event is not None and stop_event.is_set():
                    stopped_early["flag"] = True
                    break
                if i == 0:
                    hits.append({
                        "clause_id": c.id,
                        "category": "non_compete",
                        "confidence": 0.93,
                        "quote": c.text[:100],
                    })
                _t.sleep(0.05)
            return hits

    class FastProvider(llm.Provider):
        def chat(self, system, user, **kw):
            if "overview" in system:
                return json.dumps({"overview": "Short summary."})
            _t.sleep(0.08)
            return json.dumps({"summary": "ok", "flags": []})

    clauses_text = "\n\n".join(
        [f"1. Non-Compete. Contractor shall not compete with Client."]
        + [f"{i}. Clause {i}. Routine clause text here." for i in range(2, 40)]
    )
    t0 = _t.monotonic()
    rev = analyze(
        clauses_text,
        role="freelancer",
        providers=[FastProvider("cloudflare", "", "", "llama", "test")],
        classifier=SlowStoppableClassifier(),
        classifier_mode="augment",
    )
    elapsed = _t.monotonic() - t0
    assert stopped_early["flag"] is True, "background ONNX must stop once hosted AI finishes"
    assert elapsed < 1.0, f"should not wait for all 40 slow batches (took {elapsed:.2f}s)"
    assert any(f["source"] == "classifier" and f["category"] == "non_compete" for f in rev.flags)
