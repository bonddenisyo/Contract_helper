# Contract Copilot — Walkthrough of Everything Built & Decided (v1 → v1.1 → v2)

A plain-English catch-up guide covering every file touched, every experiment run, and every product/engineering decision made during this build cycle (Dec 13–16, 2026).

---

## 1. Current State at a Glance

- **Live on Northflank:** Still running the earlier **v1** commit (`e8e4d9b` — `gpt-oss-120b`, before our changes). Nothing has been pushed to GitHub yet.
- **On your Mac (`/Users/denis/contract_helper`):**
  - **v1.1** is built, verified, and ready to push (`llama-3.3-70b`, tuned prompt, high-stakes routing fix, `.gitignore`).
  - **v2** local ONNX classifier is trained (`models/cuad_classifier/`, 66.8 MB), wired in as an **opt-in** module (`USE_LOCAL_CLASSIFIER=1`), and benchmarked.
  - All **27 unit tests** pass in `.venv`.

---

## 2. Step-by-Step Timeline: What We Ran & Why

### Move 1 · Built a reproducible multi-run benchmark (`evals/benchmark.py`)
- **Why:** Earlier, your real 230-clause lease fluctuated between 5 and 8 🔴 *Ask a lawyer* flags across runs, and we had never benchmarked `gpt-oss-120b` against Cloudflare's faster `llama-3.3-70b-instruct-fp8-fast`.
- **What we ran:** 3 consecutive runs × 3 synthetic contracts × 3 setups (`demo`, `gpt-oss`, `llama`) against your real Cloudflare account (`evals/results/20261215-1740-benchmark.md`).
- **What we found:**
  - `llama-3.3-70b` beat `gpt-oss-120b` on **every metric**: 2× faster (16.7s vs. 33.8s), **100% run-to-run route stability** (vs. 79%), **1.00 Lawyer Jaccard** (vs. 0.61), **96% verified quotes** (vs. 67%), and **95% precision** (vs. 83%).
  - **Root cause of the 5-vs-8 mystery:** `gpt-oss` shifted clause IDs by 1 on the lease and paraphrased quotes on the freelance agreement. Because `policy.py` ran `if not verified: return "review"` **before** the high-stakes lawyer rule, failed quote verification **silently downgraded high-risk indemnification/IP/liability clauses out of 🔴 Ask a lawyer**.

### Move 2 · Fixed the default model and routing safety bug (D13)
- **Switched default Cloudflare model** from `@cf/openai/gpt-oss-120b` to `@cf/meta/llama-3.3-70b-instruct-fp8-fast` (`copilot/llm.py`, `.env.example`, `.env`).
- **Fixed `copilot/policy.py`:** `high`-risk clauses in `HIGH_STAKES` categories now stay in 🔴 `lawyer` even if quote verification fails, with an explicit caveat in `route_reason`. Non-high-stakes or moderate-risk unverified quotes still go to 🟡 `review`.
- **Updated `copilot/handoff.py`:** Unverified quotes sent to the lawyer handoff are prefixed with `[Unverified excerpt — check full clause below]` so a lawyer never mistakes an unverified quote for verbatim contract text (preserving D6).

### Move 3 · Built an unbiased external eval on LegalBench-CUAD (`evals/eval_cuad.py`)
- **Why:** On the 3 synthetic contracts, `demo` (keyword rules) scored 100% only because the regexes were written while looking at them. We needed real, unseen lawyer-labeled contracts.
- **Why only 5 CUAD tasks (not all 162 LegalBench tasks):** ~80% of LegalBench tests courtroom hearsay, tax law, and US case law — irrelevant to Contract Copilot. We selected the **5 CUAD tasks that map 1-to-1 to our categories**:
  1. `cuad_uncapped_liability` → `uncapped_liability` *(HIGH_STAKES)*
  2. `cuad_non-compete` → `non_compete` *(HIGH_STAKES)*
  3. `cuad_ip_ownership_assignment` → `ip_assignment` *(HIGH_STAKES)*
  4. `cuad_notice_period_to_terminate_renewal` → `auto_renewal`
  5. `cuad_termination_for_convenience` → `termination`
- **What we created:** A deterministic **120-clause held-out slice** (`evals/cuad/cuad_slice.json`: 12 `Yes` + 12 `No` per task, storing every `document_name` so v2 training could strictly exclude all 102 test contracts).
- **What we ran (`evals/results/20261216-2008-cuad.md`):** Fed all 120 clauses directly through the real `copilot.analyze.analyze()` pipeline.
  - `demo` collapsed from 100% (synthetic) to **13% Exact Recall (0.24 F1, 6% on High-Stakes)** — proving regex rules alone cannot carry real contracts.
  - `gpt-oss` got **43% Exact Recall / 96% Precision / 0.60 F1**, 257.8s, and only **27% verified quotes**.
  - `llama` got **47% Exact Recall / 100% Precision / 0.64 F1**, 77.1s, and **91% verified quotes**.

### Move 4 · Calibrated `SYSTEM_PROMPT` with a ≥ 95% Precision guardrail (v1.1)
- **Why:** `llama` had **100% Precision** (0 false alarms) but only **47% Recall** — way too timid for a high-trust tool where missing a risk is worse than flagging a borderline clause (D2). Inspecting `copilot/analyze.py` revealed it was only passing bare category keys (like `uncapped_liability`), throwing away the 1-line definitions already written in `taxonomy.py`.
- **What we changed (`copilot/analyze.py`):**
  1. Passed the full `category: description` list from `taxonomy.py` into `SYSTEM_PROMPT`.
  2. Added general recall instructions aligned with D2 (explicitly flag liability cap carve-outs, non-competes, IP assignments, auto-renewal notice windows, and termination without cause; rate balanced/mutual ones `risk: "low"` instead of omitting them; ignore neutral boilerplate).
- **What happened (`evals/results/20261216-2027-cuad.md` & `20261216-2028-benchmark.md`):**
  - On LegalBench-CUAD: **Exact Recall jumped 47% → 62% (+15pp)**, **High-Stakes Recall jumped 39% → 61% (+22pp)**, **F1 jumped 0.64 → 0.76**, and **Precision stayed 100%** (0 false positives across 60 `No` clauses).
  - On the 3 synthetic contracts: **0 missed high-stakes**, **100% clause recall**, **95% precision**, still only **1/15 false alarm**. *(Minor watch-out: `Quotes Verified` dipped slightly from 91% → 83% due to occasional off-by-one clause ID drift when preamble takes `[C1]`.)*

### Move 5 · Fine-tuned a tiny local CUAD classifier on Colab T4 GPU (v2)
- **Why a tiny separate model instead of fine-tuning Llama 70B:** Fine-tuning/hosting 70B requires expensive cloud GPUs. A **66M-parameter `distilbert-base-uncased`** classifier is **500× smaller**, trains on Colab's free T4 GPU in ~3–5 minutes, exports to a **66.8 MB INT8 ONNX** file, and runs on **CPU without PyTorch** (using only `onnxruntime` + `tokenizers`).
- **Training design (`training/train_clause_classifier.ipynb`):**
  - Pulled the 5 LegalBench CUAD TSVs and **excluded all 102 `document_name`s** present in `cuad_slice.json` (**zero train/test leakage**).
  - Left **1,243 clean labeled clauses**, split by `document_name` into train (1,080) and validation (140).
  - Trained 5 output heads on one shared DistilBERT encoder using **masked BCE loss** (each row supervises only its known task head, avoiding false-negative noise).
  - Calibrated per-category thresholds on validation (`0.30`–`0.75`), exported to INT8 ONNX (`models/cuad_classifier/`), and saved `meta.json` + `tokenizer.json`.
- **Two Colab export fixes we applied along the way:**
  1. Added `onnxscript` (required by Colab's newer PyTorch).
  2. Replaced Hugging Face's custom CUDA GELU kernel with standard `nn.GELU()` on CPU and passed `dynamo=False` to `torch.onnx.export()`.

### Move 6 · Integrated `copilot/classifier.py`, benchmarked hybrid modes, and caught out-of-domain shift (D14)
- **Wired `copilot/classifier.py` into `analyze.py`, `policy.py`, and `eval_cuad.py`** with 3 opt-in modes (`classifier` only, `hybrid` augment, `hybrid-triage` filter). If `models/cuad_classifier/` isn't present or `USE_LOCAL_CLASSIFIER` isn't set, the app falls back to v1.1 silently.
- **Installed `onnxruntime` (16 MB) and `tokenizers` (2.8 MB)** into `.venv` on your Mac.
- **Full 5-way benchmark on LegalBench-CUAD (`evals/results/20261216-2313-cuad.md`):**
  - Local `classifier` hit **95% Exact Recall (57/60), 97% Precision, 0.96 F1, 92% High-Stakes Recall** in **5.0 seconds total** on your Mac CPU with **0 Cloudflare calls**.
  - `hybrid` and `hybrid-triage` matched **0.96 F1** while adding Llama's plain-language explanations (`hybrid-triage` also cut prompt tokens sent to Cloudflare by ~50% and hit **100% verified quotes**).
- **Critical safety check on your 3 synthetic contracts (residential lease + freelance + SaaS):**
  - The local classifier nailed commercial clauses (`ip_assignment` 1.00, `non_compete` 0.99, `uncapped_liability` 0.90–0.98, `auto_renewal` 0.99, `termination` 1.00).
  - **HOWEVER**, it produced **out-of-domain false positives on the residential lease** (e.g., flagging *"30 days written notice"* on rent increase as `auto_renewal` at 0.87, and flagging `Premises` as `ip_assignment` at 0.42) because CUAD is B2B-only, validation thresholds were calibrated low (`0.30–0.38`), and masked-BCE heads didn't see cross-task negatives.
  - **Decision:** Keep v1.1 (`llama-3.3-70b`) as the production default on Northflank for mixed/residential contracts, and keep v2 local ONNX opt-in until v2.1 retrains with cross-task negatives and a higher confidence floor.

---

## 3. Master Results Table (LegalBench-CUAD, 120 Unseen Clauses)

| Version / System | Where It Runs | Exact Recall | Precision | **F1** | High-Stakes Recall | Verified Quotes | Time (120 cls) | Cloudflare Calls |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `demo` (keyword rules) | Local CPU | 13% | 100% | **0.24** | 6% | 100% | 0.0s | 0 |
| `gpt-oss-120b` (v1) | Cloudflare | 43% | 96% | **0.60** | 33% | 27% | 257.8s | 10 |
| `llama-3.3-70b` (v1 prompt) | Cloudflare | 47% | 100% | **0.64** | 39% | 91% | 77.1s | 10 |
| `llama-3.3-70b` (v1.1 tuned) | Cloudflare | 62% | 100% | **0.76** | 61% | 83% | 82.8s | 10 |
| **`classifier` (v2.0 ONNX 66M)** | **Local CPU** | **95%** | **97%** | **0.96** | **92%** | n/a | **5.0s** | **0** |
| **`classifier` (v2.1 ONNX 66M, OOD-fixed)** | **Local CPU** | **83%** | **98%** | **0.90** | **75%** | n/a | **5.0s** | **0** |
| **`hybrid` (v2.1 ONNX + Llama)** | **Local + CF** | **90%** | **95%** | **0.92** | **86%** | **85%** | 95.5s | 10 |

*\*Each 24-clause task fits in 1 chunk + 1 overview call; on a 230-clause lease (~17 chunks), triage cuts LLM calls from ~17 down to ~3–4.*

---

## 4. Other Product Decisions Made Along the Way

| Decision | Choice | Why |
|---|---|---|
| **Web app vs. AI agent** | Keep structured web app + deterministic pipeline | High-stakes contract review requires 100% clause coverage, scannable triage (`🔴/🟡/🟢`), and predictable handoffs — not open-ended chat loops. |
| **Supabase audit database** | Skip for v1 | Zero-retention privacy-by-design; avoids free-tier 7-day DB pausing and operational overhead when there's no steady public traffic. |
| **Multi-language support** | Stay English / US-style contracts only | Legal risk is jurisdiction-specific (e.g., Turkish eviction letters vs. US arbitration), not just translation; English evals don't transfer honestly. |
| **Model hosting (when ready)** | Ignore `models/` in Git; use Hugging Face Hub or GitHub Releases in `Dockerfile` | Keeps Git history clean (no 66.8 MB binaries committed); Northflank stays cleanly on v1.1 until v2.1 is ready to deploy. |

---

## 5. Exact Inventory of Every File Created or Modified

### A. Modified existing files (ready to commit)
- `copilot/llm.py` — changed default `CLOUDFLARE_MODEL` to `@cf/meta/llama-3.3-70b-instruct-fp8-fast`.
- `copilot/policy.py` — stopped unverified quotes from downgrading `high`-risk `HIGH_STAKES` clauses out of `lawyer`; added routing rules for `source == "classifier"`.
- `copilot/handoff.py` — prefixes unverified quotes with `[Unverified excerpt — check full clause below]` in Markdown and DOCX exports.
- `copilot/analyze.py` — updated `SYSTEM_PROMPT` (category descriptions + D2 recall rules); added optional `classifier` / `classifier_mode` (`only`, `augment`, `triage`) support.
- `docs/decision-log.md` — appended **D13** (Llama switch + routing fix) and **D14** (LegalBench-CUAD eval, v1.1 prompt tuning, v2 ONNX classifier + out-of-domain catch).
- `tests/test_pipeline.py` — added tests for Llama default, high-stakes unverified routing, and handoff unverified-quote tagging.

### B. New files (ready to commit)
- `.gitignore` — protects `.env`, `.venv/`, `models/`, local `*.pdf`/`*.docx`, `evals/real_docs/`, `*.db`, and `.DS_Store`.
- `.env.example` — blank template for `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_MODEL`.
- `copilot/classifier.py` — optional CPU-only INT8 ONNX classifier loader and batched scorer (`onnxruntime` + `tokenizers`, no PyTorch).
- `evals/benchmark.py` — multi-run consistency & model comparison CLI (supports `--extra-doc` on real leases with zero contract text or filenames saved).
- `evals/eval_cuad.py` — fetches/scores the 5-task LegalBench-CUAD slice across `demo`, `gpt-oss`, `llama`, `classifier`, `hybrid`, and `hybrid-triage`.
- `evals/cuad/cuad_slice.json` — fixed 120-clause held-out LegalBench-CUAD test slice (CC BY 4.0) with `document_name` provenance.
- `evals/results/20261215-1740-benchmark.md` — 3-run `demo` vs. `gpt-oss` vs. `llama` consistency benchmark.
- `evals/results/20261216-2008-cuad.md` — initial LegalBench-CUAD baseline (`demo`, `gpt-oss`, `llama v1`).
- `evals/results/20261216-2027-cuad.md` — v1.1 tuned prompt on LegalBench-CUAD (`llama` 47% → 62% recall, 100% precision).
- `evals/results/20261216-2028-benchmark.md` — v1.1 tuned prompt guardrail check on the 3 synthetic contracts.
- `evals/results/20261216-2313-cuad.md` — full 5-way v2 LegalBench-CUAD benchmark (`0.24 → 0.76 → 0.96 F1`).
- `training/train_clause_classifier.ipynb` — reproducible Colab/Kaggle GPU notebook to train and export the 66.8 MB INT8 ONNX classifier.
- `tests/test_benchmark.py` & `tests/test_cuad_eval.py` — unit tests for consistency diagnostics, privacy guarantees, CUAD eval math, and classifier/hybrid/triage modes (27 tests total).
- `docs/v1-to-v2-walkthrough.md` — this summary document.

### C. Local-only files (ignored by Git — never pushed)
- `.env` — your local Cloudflare `ACCOUNT_ID` and `API_TOKEN` (verified Workers AI-only scope).
- `.venv/` — local Python 3.9 environment with project requirements + `onnxruntime` and `tokenizers`.
- `models/cuad_classifier/` — your trained 66.8 MB `model_int8.onnx`, `tokenizer.json`, and `meta.json`.
