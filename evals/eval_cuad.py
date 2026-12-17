"""External held-out evaluation on a LegalBench-CUAD slice (real lawyer-labeled clauses).

Maps 5 unambiguous LegalBench CUAD tasks directly onto Contract Copilot's taxonomy
and runs them through the real production `copilot.analyze.analyze()` pipeline.

Usage:
  # Build/refresh the deterministic 120-clause slice from Hugging Face (or --tsv-dir)
  python -m evals.eval_cuad --fetch --per-class 12

  # Score rules baseline offline
  python -m evals.eval_cuad --models demo

  # Score rules vs. current default (Llama) vs. previous default (gpt-oss)
  python -m evals.eval_cuad --models demo,gpt-oss,llama

Dataset attribution:
  LegalBench (Guha et al., 2023) / CUAD (Hendrycks et al., 2021), CC BY 4.0.
  Source: https://huggingface.co/datasets/nguha/legalbench
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from copilot.analyze import analyze  # noqa: E402
from copilot.classifier import ClauseClassifier, load_classifier  # noqa: E402
from copilot.clauses import Clause  # noqa: E402
from copilot.taxonomy import HIGH_STAKES  # noqa: E402
from evals.benchmark import (  # noqa: E402
    MeteredProvider,
    build_cloudflare_provider,
    resolve_model_spec,
)

try:
    from dotenv import load_dotenv

    load_dotenv(ROOT.parent / ".env")
except ImportError:
    pass

HF_BASE = "https://huggingface.co/datasets/nguha/legalbench/resolve/main/data"
DEFAULT_SLICE = ROOT / "cuad" / "cuad_slice.json"

# 1-to-1 mapping from LegalBench CUAD task -> Contract Copilot category
CUAD_TASKS: list[dict] = [
    {
        "task": "cuad_uncapped_liability",
        "category": "uncapped_liability",
        "high_stakes": True,
        "role": "small_business",
    },
    {
        "task": "cuad_non-compete",
        "category": "non_compete",
        "high_stakes": True,
        "role": "freelancer",
    },
    {
        "task": "cuad_ip_ownership_assignment",
        "category": "ip_assignment",
        "high_stakes": True,
        "role": "freelancer",
    },
    {
        "task": "cuad_notice_period_to_terminate_renewal",
        "category": "auto_renewal",
        "high_stakes": False,
        "role": "small_business",
    },
    {
        "task": "cuad_termination_for_convenience",
        "category": "termination",
        "high_stakes": False,
        "role": "small_business",
    },
]


def _clean_clause_text(text: str) -> str:
    """Collapse internal line breaks/whitespace so each item stays one clause."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    # Avoid leading numbering that could confuse split_clauses
    cleaned = re.sub(r"^(?:Section|Article)?\s*\d+(?:\.\d+)*[.)]\s*", "", cleaned, flags=re.I)
    return cleaned


def _parse_tsv(tsv_text: str) -> list[dict]:
    rows = list(csv.DictReader(tsv_text.splitlines(), delimiter="\t"))
    out = []
    for r in rows:
        ans = (r.get("answer") or "").strip().lower()
        if ans not in ("yes", "no"):
            continue
        text = _clean_clause_text(r.get("text") or "")
        # Keep clauses reasonably sized so one clause stays readable and fits chunk budgets
        if len(text) < 30 or len(text) > 1500:
            continue
        out.append({
            "index": str(r.get("index", "")),
            "document_name": str(r.get("document_name", "")),
            "answer": ans == "yes",
            "text": text,
        })
    return out


def build_slice(per_class: int = 12, seed: int = 42, tsv_dir: Path | None = None) -> dict:
    """Build a balanced, deterministic LegalBench-CUAD slice."""
    rng = random.Random(seed)
    tasks_out = []
    for cfg in CUAD_TASKS:
        task_name = cfg["task"]
        if tsv_dir is not None:
            tsv_text = (tsv_dir / f"{task_name}.tsv").read_text(encoding="utf-8")
        else:
            url = f"{HF_BASE}/{task_name}/test.tsv"
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            tsv_text = resp.text

        rows = _parse_tsv(tsv_text)
        pos = [r for r in rows if r["answer"]]
        neg = [r for r in rows if not r["answer"]]
        if len(pos) < per_class or len(neg) < per_class:
            raise ValueError(f"{task_name}: not enough rows (yes={len(pos)}, no={len(neg)})")

        # Prefer distinct documents when sampling
        rng.shuffle(pos)
        rng.shuffle(neg)
        chosen = pos[:per_class] + neg[:per_class]
        rng.shuffle(chosen)
        tasks_out.append({
            **cfg,
            "items": chosen,
        })

    return {
        "source": "nguha/legalbench (CUAD tasks, CC BY 4.0)",
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "seed": seed,
        "per_class": per_class,
        "tasks": tasks_out,
    }


def _pack_as_contract(items: list[dict]) -> str:
    """Pack clause items as a numbered contract so C1..CN align 1-to-1 with items."""
    return "\n\n".join(f"{i}. {it['text']}" for i, it in enumerate(items, start=1))


def _f1(prec: float, rec: float) -> float:
    return (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0


def score_task(task_cfg: dict, model_spec: str, provider_factory=None,
               classifier: ClauseClassifier | None = None) -> dict:
    """Run Contract Copilot's production pipeline on one CUAD task slice."""
    items = task_cfg["items"]
    target_cat = task_cfg["category"]
    contract_text = _pack_as_contract(items)
    spec_lower = model_spec.strip().lower()

    t0 = time.monotonic()
    if spec_lower == "demo":
        review = analyze(contract_text, role=task_cfg["role"], demo=True)
        calls, errs = 0, 0
    elif spec_lower == "classifier":
        clf = classifier or load_classifier()
        if clf is None:
            raise RuntimeError(
                "Local ONNX classifier not found. Train it with training/train_clause_classifier.ipynb "
                "and unzip into models/cuad_classifier/ (and install onnxruntime + tokenizers)."
            )
        review = analyze(contract_text, role=task_cfg["role"], classifier=clf, classifier_mode="only", demo=False)
        calls, errs = 0, 0
    elif spec_lower in ("hybrid", "hybrid-triage"):
        clf = classifier or load_classifier()
        if clf is None:
            raise RuntimeError(
                "Local ONNX classifier not found. Unzip cuad_classifier.zip into models/cuad_classifier/."
            )
        factory = provider_factory or build_cloudflare_provider
        metered = MeteredProvider(factory(resolve_model_spec("llama")))
        mode = "triage" if spec_lower == "hybrid-triage" else "augment"
        review = analyze(
            contract_text, role=task_cfg["role"], providers=[metered], demo=False,
            classifier=clf, classifier_mode=mode,
        )
        calls, errs = metered.calls, metered.errors
    else:
        model_id = resolve_model_spec(model_spec)
        factory = provider_factory or build_cloudflare_provider
        metered = MeteredProvider(factory(model_id))
        review = analyze(contract_text, role=task_cfg["role"], providers=[metered], demo=False)
        calls, errs = metered.calls, metered.errors
    dt = time.monotonic() - t0

    if len(review.clauses) != len(items):
        raise RuntimeError(
            f"{task_cfg['task']}: expected {len(items)} clauses after split_clauses, got {len(review.clauses)}"
        )

    by_clause: dict[str, list[dict]] = {}
    for f in review.flags:
        by_clause.setdefault(f["clause_id"], []).append(f)

    tp = fp = fn = tn = 0
    any_flag_tp = 0
    lawyer_tp = 0
    rescued_by_rules = 0
    model_only_tp = 0

    for idx, item in enumerate(items, start=1):
        cid = f"C{idx}"
        fs = by_clause.get(cid, [])
        exact_matches = [f for f in fs if f["category"] == target_cat]
        is_pos = bool(item["answer"])

        if is_pos:
            if exact_matches:
                tp += 1
                if any(f.get("source") == "rules" for f in exact_matches) and not any(
                    f.get("source") in ("model", "model+rules") for f in exact_matches
                ):
                    rescued_by_rules += 1
                else:
                    model_only_tp += 1
            else:
                fn += 1
            if fs:
                any_flag_tp += 1
            if any(f["route"] in ("review", "lawyer") for f in fs):
                lawyer_tp += 1
        else:
            if exact_matches:
                fp += 1
            else:
                tn += 1

    ai_flags = [f for f in review.flags if f.get("source") in ("model", "model+rules", "model+classifier")]
    verified_ai = sum(1 for f in ai_flags if f.get("verified"))

    pos_total = tp + fn
    neg_total = fp + tn
    recall = tp / pos_total if pos_total else 0.0
    any_recall = any_flag_tp / pos_total if pos_total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = _f1(precision, recall)

    return {
        "task": task_cfg["task"],
        "category": target_cat,
        "high_stakes": bool(task_cfg.get("high_stakes", target_cat in HIGH_STAKES)),
        "model": model_spec,
        "n_items": len(items),
        "pos_total": pos_total,
        "neg_total": neg_total,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "any_flag_tp": any_flag_tp,
        "rescued_by_rules": rescued_by_rules,
        "recall": round(recall, 4),
        "any_flag_recall": round(any_recall, 4),
        "precision": round(precision, 4),
        "f1": round(f1, 4),
        "ai_flags": len(ai_flags),
        "verified_ai": verified_ai,
        "elapsed_sec": round(dt, 2),
        "llm_calls": calls,
        "llm_errors": errs,
        "warnings": list(review.warnings),
    }


def aggregate_model(model_spec: str, rows: list[dict]) -> dict:
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    fn = sum(r["fn"] for r in rows)
    tn = sum(r["tn"] for r in rows)
    any_tp = sum(r["any_flag_tp"] for r in rows)
    pos = tp + fn

    hs_rows = [r for r in rows if r["high_stakes"]]
    hs_tp = sum(r["tp"] for r in hs_rows)
    hs_any = sum(r["any_flag_tp"] for r in hs_rows)
    hs_pos = sum(r["pos_total"] for r in hs_rows)

    rec = tp / pos if pos else 0.0
    any_rec = any_tp / pos if pos else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = _f1(prec, rec)

    ai_total = sum(r["ai_flags"] for r in rows)
    ai_ver = sum(r["verified_ai"] for r in rows)

    return {
        "model": model_spec,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "pos_total": pos,
        "recall": round(rec, 4),
        "any_flag_recall": round(any_rec, 4),
        "precision": round(prec, 4),
        "f1": round(f1, 4),
        "hs_exact_recall": round(hs_tp / hs_pos, 4) if hs_pos else 0.0,
        "hs_any_recall": round(hs_any / hs_pos, 4) if hs_pos else 0.0,
        "hs_pos": hs_pos,
        "rescued_by_rules": sum(r["rescued_by_rules"] for r in rows),
        "quote_verified": round(ai_ver / ai_total, 4) if ai_total else None,
        "total_sec": round(sum(r["elapsed_sec"] for r in rows), 1),
        "llm_calls": sum(r["llm_calls"] for r in rows),
        "warnings": sum(len(r["warnings"]) for r in rows),
    }


def render_cuad_report(slice_data: dict, model_aggs: list[dict], by_model: dict[str, list[dict]]) -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    n_tasks = len(slice_data["tasks"])
    n_clauses = sum(len(t["items"]) for t in slice_data["tasks"])
    lines = [
        f"# LegalBench-CUAD external eval report: {now}",
        "",
        f"Source: {slice_data['source']}  |  Tasks: {n_tasks}  |  Clauses: {n_clauses} ({slice_data['per_class']} Yes / {slice_data['per_class']} No per task, seed={slice_data['seed']})",
        "",
        "> Evaluation design: Clauses are fed directly into Contract Copilot's production `analyze()` pipeline (no custom LegalBench prompt). "
        "**Exact Recall / Precision / F1** requires matching the exact target category; **Any-Flag Recall** counts catching a `Yes` clause under any risk category.",
        "",
        "## 1. Overall comparison (micro-averaged across all 5 CUAD tasks)",
        "",
        "| Model | Exact Recall | Precision | F1 | Any-Flag Recall | High-Stakes Exact / Any Recall | Rules Rescues | Quotes Verified | Total Sec | LLM Calls | Warnings |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for a in model_aggs:
        qv = f"{a['quote_verified']:.0%}" if a["quote_verified"] is not None else "n/a"
        lines.append(
            f"| `{a['model']}` | {a['recall']:.0%} ({a['tp']}/{a['pos_total']}) | {a['precision']:.0%} | **{a['f1']:.2f}** | "
            f"{a['any_flag_recall']:.0%} | {a['hs_exact_recall']:.0%} / {a['hs_any_recall']:.0%} | "
            f"{a['rescued_by_rules']} | {qv} | {a['total_sec']:.1f}s | {a['llm_calls']} | {a['warnings']} |"
        )

    lines.extend(["", "## 2. Per-category breakdown", ""])
    for t in slice_data["tasks"]:
        hs_tag = " *(HIGH_STAKES)*" if t.get("high_stakes") else ""
        lines.append(f"### `{t['category']}` ← `{t['task']}`{hs_tag}")
        lines.append("")
        lines.append("| Model | TP | FP | FN | TN | Exact Recall | Precision | F1 | Any-Flag Recall | Rules Rescues | Sec |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for a in model_aggs:
            r = next(x for x in by_model[a["model"]] if x["task"] == t["task"])
            lines.append(
                f"| `{r['model']}` | {r['tp']} | {r['fp']} | {r['fn']} | {r['tn']} | "
                f"{r['recall']:.0%} | {r['precision']:.0%} | {r['f1']:.2f} | {r['any_flag_recall']:.0%} | "
                f"{r['rescued_by_rules']} | {r['elapsed_sec']:.1f}s |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def run_cuad_eval(
    slice_data: dict,
    model_specs: list[str],
    provider_factory=None,
    classifier: ClauseClassifier | None = None,
    verbose: bool = True,
) -> tuple[list[dict], dict[str, list[dict]], str]:
    by_model: dict[str, list[dict]] = {}
    aggs: list[dict] = []
    for spec in model_specs:
        rows = []
        for t in slice_data["tasks"]:
            if verbose:
                print(f"[{spec}] {t['task']} ({len(t['items'])} clauses)...", flush=True)
            row = score_task(t, spec, provider_factory=provider_factory, classifier=classifier)
            rows.append(row)
            if verbose:
                print(
                    f"    done in {row['elapsed_sec']:.1f}s | exact_rec={row['recall']:.0%} "
                    f"prec={row['precision']:.0%} f1={row['f1']:.2f} any_rec={row['any_flag_recall']:.0%}",
                    flush=True,
                )
        by_model[spec] = rows
        aggs.append(aggregate_model(spec, rows))

    report = render_cuad_report(slice_data, aggs, by_model)
    return aggs, by_model, report


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate Contract Copilot on a LegalBench-CUAD slice.")
    ap.add_argument("--slice", type=Path, default=DEFAULT_SLICE, help="Path to saved CUAD slice JSON.")
    ap.add_argument("--fetch", action="store_true", help="Build/refresh the CUAD slice before running.")
    ap.add_argument("--tsv-dir", type=Path, default=None, help="Optional local folder with <task>.tsv files.")
    ap.add_argument("--per-class", type=int, default=12, help="Yes and No clauses per task (default: 12).")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic sampling seed.")
    ap.add_argument("--models", default="demo,llama", help="Comma-separated models (demo, gpt-oss, llama).")
    ap.add_argument("--out", type=Path, default=None, help="Output Markdown report path.")
    args = ap.parse_args()

    if args.fetch or not args.slice.exists():
        slice_data = build_slice(per_class=args.per_class, seed=args.seed, tsv_dir=args.tsv_dir)
        args.slice.parent.mkdir(parents=True, exist_ok=True)
        args.slice.write_text(json.dumps(slice_data, indent=2), encoding="utf-8")
        print(f"Saved CUAD slice to {args.slice}")
    else:
        slice_data = json.loads(args.slice.read_text(encoding="utf-8"))

    model_specs = [m.strip() for m in args.models.split(",") if m.strip()]
    _, _, report = run_cuad_eval(slice_data, model_specs)
    print("\n" + report)

    out_path = args.out or (ROOT / "results" / f"{datetime.now():%Y%m%d-%H%M}-cuad.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    print(f"Saved report to {out_path}")


if __name__ == "__main__":
    main()
