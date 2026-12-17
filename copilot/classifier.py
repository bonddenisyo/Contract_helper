"""Optional Stage-1 local ONNX clause classifier (v2).

Loads the quantized INT8 DistilBERT bundle exported by
`training/train_clause_classifier.ipynb` using only `onnxruntime`, `tokenizers`,
and `numpy` (no PyTorch or Transformers needed at runtime).

If the model directory or optional runtime packages are missing, `load_classifier()`
returns None and the pipeline falls back cleanly to v1.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Iterable

from .clauses import Clause

log = logging.getLogger("copilot.classifier")

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "cuad_classifier"


class ClauseClassifier:
    """CPU-only INT8 ONNX multi-head clause classifier."""

    def __init__(self, model_dir: Path, session, tokenizer, meta: dict):
        self.model_dir = model_dir
        self._session = session
        self._tokenizer = tokenizer
        self.meta = meta
        self.categories: list[str] = list(meta["categories"])
        self.thresholds: dict[str, float] = {
            k: float(v) for k, v in meta.get("thresholds", {}).items()
        }
        self.max_length: int = int(meta.get("max_length", 384))
        self.name: str = f"local-onnx ({meta.get('base_model', 'distilbert')})"

    def score_texts(
        self,
        texts: list[str],
        batch_size: int = 4,
        stop_event: threading.Event | None = None,
        deadline: float | None = None,
    ) -> list[dict[str, float]]:
        """Return per-category probabilities for each text (stops early if stop_event/deadline fires)."""
        import numpy as np

        if not texts:
            return []
        results: list[dict[str, float]] = []
        for start in range(0, len(texts), batch_size):
            if stop_event is not None and stop_event.is_set():
                log.info("local ONNX stopped after %d/%d clauses (hosted AI finished)", len(results), len(texts))
                break
            if deadline is not None and time.monotonic() >= deadline:
                log.info("local ONNX hit time cap after %d/%d clauses", len(results), len(texts))
                break
            batch = texts[start : start + batch_size]
            encs = (
                self._tokenizer.encode_batch(batch)
                if hasattr(self._tokenizer, "encode_batch")
                else [self._tokenizer.encode(t) for t in batch]
            )
            # Truncate and dynamically pad in NumPy (version-independent across tokenizers 0.20..1.x,
            # and faster/lower-RAM on CPU than padding short clauses to max_length).
            raw_ids: list[list[int]] = []
            for e in encs:
                ids = [tid for tid, m in zip(e.ids, e.attention_mask) if m]
                if len(ids) > self.max_length:
                    ids = ids[: self.max_length - 1] + [ids[-1]]
                raw_ids.append(ids)
            seq_len = max(1, max(len(ids) for ids in raw_ids))
            input_ids = np.zeros((len(raw_ids), seq_len), dtype=np.int64)
            attention_mask = np.zeros((len(raw_ids), seq_len), dtype=np.int64)
            for i, ids in enumerate(raw_ids):
                input_ids[i, : len(ids)] = ids
                attention_mask[i, : len(ids)] = 1
            logits = self._session.run(
                ["logits"],
                {"input_ids": input_ids, "attention_mask": attention_mask},
            )[0]
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
            for row in probs:
                results.append({
                    cat: float(row[i]) for i, cat in enumerate(self.categories)
                })
        return results

    def predict(
        self,
        clauses: Iterable[Clause],
        threshold_override: float | None = None,
        stop_event: threading.Event | None = None,
        deadline: float | None = None,
    ) -> list[dict]:
        """Return flagged (clause_id, category, confidence, quote) hits above threshold."""
        clause_list = list(clauses)
        if not clause_list:
            return []
        scores = self.score_texts(
            [c.text for c in clause_list],
            stop_event=stop_event,
            deadline=deadline,
        )
        hits: list[dict] = []
        for c, prob_map in zip(clause_list, scores):
            for cat, prob in prob_map.items():
                thr = threshold_override if threshold_override is not None else self.thresholds.get(cat, 0.5)
                if prob >= thr:
                    hits.append({
                        "clause_id": c.id,
                        "category": cat,
                        "confidence": round(prob, 4),
                        "quote": c.text.strip()[:300],
                    })
        return hits

    def candidate_clause_ids(self, clauses: Iterable[Clause], min_prob: float = 0.25) -> set[str]:
        """For triage mode: return clause IDs with any category probability >= min_prob."""
        clause_list = list(clauses)
        if not clause_list:
            return set()
        scores = self.score_texts([c.text for c in clause_list])
        return {
            c.id for c, prob_map in zip(clause_list, scores)
            if prob_map and max(prob_map.values()) >= min_prob
        }


def resolve_model_dir(model_dir: Path | str | None = None) -> Path:
    if model_dir is not None:
        return Path(model_dir)
    env_dir = os.environ.get("CLASSIFIER_MODEL_DIR", "").strip()
    return Path(env_dir) if env_dir else DEFAULT_MODEL_DIR


@lru_cache(maxsize=4)
def _load_cached(resolved_dir: str) -> ClauseClassifier | None:
    d = Path(resolved_dir)
    onnx_path = d / "model_int8.onnx"
    tok_path = d / "tokenizer.json"
    meta_path = d / "meta.json"
    if not (onnx_path.is_file() and tok_path.is_file() and meta_path.is_file()):
        return None
    try:
        import onnxruntime as ort
        from tokenizers import Tokenizer
    except ImportError as e:
        log.info("local classifier skipped (missing optional dependency: %s)", e)
        return None

    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        tok = Tokenizer.from_file(str(tok_path))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.environ.get("ONNX_THREADS", "2"))
        opts.inter_op_num_threads = 1
        opts.enable_mem_pattern = True
        sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        log.info("loaded local ONNX classifier (%s) from %s", meta.get("version", "v2"), d)
        return ClauseClassifier(d, sess, tok, meta)
    except Exception as e:
        log.warning("local ONNX classifier failed to load; falling back to hosted AI only: %s", e)
        return None


def load_classifier(model_dir: Path | str | None = None) -> ClauseClassifier | None:
    return _load_cached(str(resolve_model_dir(model_dir)))
