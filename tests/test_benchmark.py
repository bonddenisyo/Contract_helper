import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from copilot import llm  # noqa: E402
from evals.benchmark import (  # noqa: E402
    analyze_consistency,
    load_cases,
    resolve_model_spec,
    run_benchmark,
)

LEASE = json.loads((ROOT / "evals/dataset/lease_harbor_view.json").read_text())
LEASE["labeled"] = True


def _fake_run(snapshot: dict[str, dict]) -> dict:
    lawyer_ids = sorted(
        (cid for cid, s in snapshot.items() if s["route"] == "lawyer"),
        key=lambda x: int(x[1:]),
    )
    return {
        "lawyer_clause_ids": lawyer_ids,
        "clause_snapshot": snapshot,
    }


def test_model_alias_resolution():
    assert resolve_model_spec("demo") == "demo"
    assert resolve_model_spec("gpt-oss") == "@cf/openai/gpt-oss-120b"
    assert resolve_model_spec("llama") == "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
    assert resolve_model_spec("@cf/custom/model") == "@cf/custom/model"


def test_consistency_identical_runs_are_100_percent_stable():
    snap = {
        "C9": {"route": "lawyer", "risk": "high", "category": "indemnification",
               "confidence": 0.9, "source": "model", "verified": True, "ai_failed": False},
        "C2": {"route": "review", "risk": "medium", "category": "auto_renewal",
               "confidence": 0.85, "source": "model", "verified": True, "ai_failed": False},
    }
    c = analyze_consistency([_fake_run(snap), _fake_run(snap), _fake_run(snap)])
    assert c["lawyer_exact_match"] is True
    assert c["lawyer_jaccard"] == 1.0
    assert c["route_stability"] == 1.0
    assert c["unstable_clauses"] == []


def test_consistency_detects_risk_confidence_and_timeout_flips():
    r1 = _fake_run({
        "C9": {"route": "lawyer", "risk": "high", "category": "indemnification",
               "confidence": 0.9, "source": "model", "verified": True, "ai_failed": False},
        "C5": {"route": "lawyer", "risk": "high", "category": "deposit",
               "confidence": 0.55, "source": "model", "verified": True, "ai_failed": False},
        "C210": {"route": "lawyer", "risk": "medium", "category": "indemnification",
                 "confidence": None, "source": "rules", "verified": True, "ai_failed": True},
    })
    r2 = _fake_run({
        "C9": {"route": "review", "risk": "medium", "category": "indemnification",
               "confidence": 0.9, "source": "model", "verified": True, "ai_failed": False},
        "C5": {"route": "review", "risk": "high", "category": "deposit",
               "confidence": 0.75, "source": "model", "verified": True, "ai_failed": False},
        "C210": {"route": "review", "risk": "medium", "category": "indemnification",
                 "confidence": 0.8, "source": "model", "verified": True, "ai_failed": False},
    })
    c = analyze_consistency([r1, r2])
    assert c["lawyer_exact_match"] is False
    assert c["lawyer_counts"] == [3, 0]
    assert c["lawyer_jaccard"] == 0.0
    assert c["route_stability"] == 0.0

    by_id = {u["clause_id"]: u for u in c["unstable_clauses"]}
    assert by_id["C9"]["lawyer_flipped"] is True
    assert "risk rating flip" in by_id["C9"]["cause"]
    assert "confidence crossed 0.60" in by_id["C5"]["cause"]
    assert "timeout / AI call failed" in by_id["C210"]["cause"]


def test_benchmark_compares_demo_and_mock_models():
    call_counter = {"n": 0}

    class MockModelProvider(llm.Provider):
        def chat(self, system, user, **kw):
            if "overview" in system:
                return json.dumps({"overview": "Short summary of this lease."})
            call_counter["n"] += 1
            # Simulate slight instability on C9 for gpt-oss: run 1 high, run 2 medium
            is_oss = "gpt-oss" in self.model
            risk_c9 = "high" if (not is_oss or call_counter["n"] % 2 == 1) else "medium"
            return json.dumps({
                "summary": "Lease has indemnification risk.",
                "flags": [
                    {
                        "clause_id": "C10",
                        "category": "indemnification",
                        "risk": risk_c9,
                        "confidence": 0.9,
                        "quote": "Tenant shall indemnify and hold harmless Landlord",
                        "explanation": "Broad indemnity.",
                        "suggestion": "Limit to tenant negligence.",
                    },
                ],
            })

    def factory(model_id: str) -> llm.Provider:
        return MockModelProvider("cloudflare", "https://example.invalid", "k", model_id, "test")

    summaries, all_results, report = run_benchmark(
        [LEASE], ["demo", "gpt-oss", "llama"], runs=2, provider_factory=factory, verbose=False
    )
    assert len(summaries) == 3
    assert "## 1. Model comparison" in report
    assert "## 2. Consistency & lawyer-handoff stability" in report
    assert "`demo`" in report and "`gpt-oss`" in report and "`llama`" in report
    assert all_results["gpt-oss"][LEASE["name"]][0]["llm_calls"] >= 1


def test_extra_doc_benchmark_leaks_no_filename_or_contract_text(tmp_path):
    secret_file = tmp_path / "John_Smith_Secret_Lease.txt"
    secret_file.write_text(
        "1. Secret Clause. Tenant John Smith agrees to UNIQUE_SECRET_PHRASE_98765 "
        "and shall indemnify and hold harmless Landlord from all claims.\n"
    )
    cases = load_cases(ROOT / "dataset", skip_dataset=True, extra_docs=[str(secret_file)], role="tenant")
    assert len(cases) == 1
    assert "John_Smith" not in cases[0]["name"]

    summaries, all_results, report = run_benchmark(cases, ["demo"], runs=2, verbose=False)
    blob = report + json.dumps({"summaries": summaries, "results": all_results})
    assert "John_Smith" not in blob
    assert "John Smith" not in blob
    assert "UNIQUE_SECRET_PHRASE_98765" not in blob
    assert "Real contract 1 (.txt, tenant)" in report
