# Decision log

Short records of product decisions: context, decision, trade-off. Add one whenever you change direction.

---

### D1 · The AI never resolves high-stakes clauses (2026-11-12)
**Context:** A missed indemnity or personal guarantee can cost a user far more than the contract is worth.
**Decision:** High-risk flags in six high-stakes categories always route to the lawyer handoff, regardless of model confidence.
**Trade-off:** More items for the user to act on. Accepted: the cost of a false alarm here is a question to a lawyer; the cost of a miss is real money.

### D2 · Mistakes are asymmetric, so the system leans toward flagging (2026-11-12)
**Context:** A missed risky clause is worse than an extra flag.
**Decision:** Keyword rules run alongside the model. When a rule fires and the model is silent, the clause goes to human review.
**Trade-off:** Rules create some noise. We track dismissal rate per category and prune rules that users consistently dismiss.

### D3 · Verify every quote (2026-11-12)
**Context:** Models sometimes "quote" text that isn't in the document.
**Decision:** Each quote is matched against its clause locally. Unverified flags are labelled and sent to human review instead of the lawyer list.
**Trade-off:** A few correct-but-paraphrased flags get demoted. Worth it for trust.

### D4 · Free hosted models first, self-hosting later (2026-11-12)
**Context:** Zero budget; need real users quickly.
**Decision:** v1 uses free tiers with fallback (Cloudflare Workers AI → Gemini → Groq → Ollama). Cloudflare first because it does not train on inputs; Gemini's free tier may.
**Trade-off:** Daily limits and some privacy exposure. Mitigated by masking and by showing the provider's policy before analysis. v2 adds a self-hosted path.

### D5 · Mask personal data locally; let users name what to hide (2026-11-12)
**Context:** Detecting names with regex is unreliable; ML name detection adds weight.
**Decision:** Automatically mask emails, phones, IBANs, card and ID numbers. Ask the user for names/addresses. Keep money, dates and durations visible because the analysis needs them.
**Trade-off:** Relies on users filling the field. Measure how often they do.

### D6 · Lawyer handoff is generated without AI (2026-11-12)
**Context:** The handoff is what a professional will read; it must not contain invented content.
**Decision:** Build it deterministically from verified quotes, explanations and the user's own notes.
**Trade-off:** Less polished prose. Accuracy matters more here.

### D7 · Don't store contracts (2026-11-12)
**Decision:** The audit log keeps flags, routes and decisions only.
**Trade-off:** Can't re-run old reviews. Users can re-upload.

---

### Known limitation: the rules were written while looking at the eval set
The keyword rules were tuned on the three synthetic contracts in `evals/dataset`, so demo-mode scores are optimistic. Next step: add a held-out set of real (anonymised) contracts that nobody tunes against, and report scores on it separately.

---

### D8 · Public web deployment on Northflank (2026-11-12)
**Context:** Users shouldn't have to install anything. A public site also means strangers can use the AI key and see shared data.
**Decision:** Deploy the same app as a Docker container on Northflank. Add guardrails for a public site: a consent checkbox before any real contract is sent to an AI provider; per-visit and daily review limits to stay inside free-tier quotas; the audit log behind an admin password; the log keeps only the kind of document ("Uploaded .pdf"), never the file name.
**Trade-off:** Limits can block a genuine user on a busy day, and the audit log resets on redeploy. Both are acceptable for a test with 10–20 users.

---

### D9 · Detect party names automatically; drop the "names to hide" field (2026-11-19)
**Context:** D5 asked users to type the names to hide. In practice almost nobody fills in an optional privacy field, so names went to the AI provider anyway.
**Decision:** Find party names from the contract's own definitions (e.g. Jane Doe ("Tenant")) and street addresses automatically. After the review, show the user exactly what was hidden. Fixed two masking bugs found while testing: phone numbers swallowing the next clause number, and emails keeping a trailing full stop.
**Trade-off:** Names that appear without a party definition (a witness, a guarantor's signature line) can be missed. Showing the hidden list makes that visible instead of silently assumed. Next: measure detection on real contracts.

---

### D10 · Say plainly that contracts are never saved, and make it true (2026-11-19)
**Context:** Listing the hidden names back to the user (D9) added a screen nobody needs. What users need is a clear promise, shown before they upload.
**Decision:** Removed the "hidden before analysis" section; masking still runs silently. Added a privacy notice next to the upload: personal details are removed before analysis, the contract is never saved, and only anonymous statistics are kept. To make that true, the audit log no longer stores clause quotes or users' notes, only categories, routes and decisions. A test checks that no contract text reaches the database.
**Trade-off:** The audit log can no longer show which wording was flagged, so tuning rules needs the eval set rather than real user data. Keep the fallback providers in line with the promise: any provider that may train on inputs (such as Gemini's free tier) should not be configured on the public site.

---

### D11 · The first real lease came back unread by the AI (2026-11-19)
**What happened:** On the first real lease, every part of the contract returned "No JSON object in model output." Cloudflare gives gpt-oss-120b a default answer budget of 256 tokens, and as a reasoning model it spent all of it thinking, so it never wrote the answer. The review silently fell back to keyword rules, and high-stakes clauses found by those rules were routed to "your decision" instead of the lawyer list.
**Decision:** Always set a real answer budget (8,000 tokens) and low reasoning effort; use smaller contract parts; retry an unreadable answer once; show one plain warning saying which clauses the AI couldn't read; when the AI fails on a clause, high-stakes rule matches go to the lawyer list. Server logs now record answer sizes and finish reasons (never text) so this kind of failure can be diagnosed.
**Lesson:** The synthetic evals never ran against the real provider, so they couldn't catch this. Running evals on the live model is now a release requirement, not a nice-to-have.

---

### D12 · One short overview, and room for very long leases (2026-11-19)
**What happened:** The first full review of a real lease (230 clauses, with addenda) worked, but the overview was about 17 paragraphs, one per contract part glued together, and the last 28 clauses timed out.
**Decision:** Each part now returns one sentence; a final short call turns those notes and the riskiest flags into a single 4–6 sentence overview, hard-capped at 8. If that call fails, a plain overview is built from the flags without AI. Six parts now run at once, and reading all parts gets up to 3 minutes before the remaining clauses fall back to the safety rules.
**Trade-off:** One extra AI call per review. Very long contracts still take a few minutes on the free tier; a faster non-reasoning model is the next lever if users find the wait too long.

---

### D13 · Switch default model to Llama 3.3 70B and stop demoting unverified high-stakes flags (2026-12-16)
**What happened:** A 3-run live benchmark (`evals/results/20261215-1740-benchmark.md`) comparing `gpt-oss-120b` against `@cf/meta/llama-3.3-70b-instruct-fp8-fast` on Cloudflare Workers AI exposed two major issues with the original setup:
1. `gpt-oss-120b` had poor run-to-run stability (79% route stability, 0.61 Lawyer Jaccard), only 67% verified quotes, off-by-one clause ID drift on the lease, and took 33.8s/contract on average. By contrast, `llama-3.3-70b-instruct-fp8-fast` achieved **100% route stability (1.00 Lawyer Jaccard)**, **100% category recall**, **95% precision**, **96% verified quotes**, and was **2× faster (16.7s/contract)**.
2. In `copilot/policy.py`, `if not verified: return "review"` (D3) ran *before* the high-stakes lawyer-handoff rule (D1). Whenever a model paraphrased a quote on an indemnification, IP assignment, or uncapped liability clause, it silently downgraded a `high`-risk `HIGH_STAKES` clause out of the lawyer handoff — causing `gpt-oss-120b` to return 0 lawyer flags on the Harbor View lease in 2 of 3 runs.

**Decision:**
- Switch the default Cloudflare model from `@cf/openai/gpt-oss-120b` to `@cf/meta/llama-3.3-70b-instruct-fp8-fast`.
- Update `copilot/policy.py` so `high`-risk clauses in `HIGH_STAKES` categories still route to `lawyer` even when quote verification fails, with an explicit caveat in `route_reason`. Non-high-stakes or non-high-risk unverified quotes still route to `review`.
- Update `copilot/handoff.py` to prefix unverified quotes with `[Unverified excerpt — check full clause below]` so the lawyer always sees the caveat next to the verified full clause (preserving D6).
- Skip standing up a server-side audit database (Supabase) for v1 to keep zero-retention privacy clean and avoid unnecessary operational overhead.

**Trade-off:** An unverified high-stakes flag could occasionally add an extra item to the lawyer handoff if a model mislabels a clause, but silent omission from the lawyer list is a far worse failure mode in a high-trust tool.

---

### D14 · External LegalBench-CUAD eval, prompt calibration (v1.1), and fine-tuned local ONNX classifier (v2) (2026-12-16)
**Context:** Our 3 synthetic contracts were too small and circular for honest model evaluation (`demo` regex rules scored 100% because the rules were written against them). We needed an unbiased external benchmark on real lawyer-labeled contracts and wanted to test whether a small fine-tuned local model could outperform zero-shot LLMs on dense commercial legalese.

**What we measured (120 unseen lawyer-labeled clauses across 5 LegalBench-CUAD tasks, 60 Yes / 60 No, zero contract overlap with training):**
- `demo` (keyword rules): **13% Exact Recall**, 100% Precision, **0.24 F1**, 6% High-Stakes Recall, 0.0s.
- `gpt-oss-120b` (Cloudflare): **43% Exact Recall**, 96% Precision, **0.60 F1**, 33% High-Stakes Recall, 27% verified quotes, 257.8s.
- `llama-3.3-70b` v1 prompt: **47% Exact Recall**, 100% Precision, **0.64 F1**, 39% High-Stakes Recall, 91% verified quotes, 77.1s.
- `llama-3.3-70b` v1.1 tuned prompt (added category definitions from `taxonomy.py` + explicit D2 recall rules): **62% Exact Recall (+15pp)**, **100% Precision**, **0.76 F1**, **61% High-Stakes Recall (+22pp)**, 82.8s.
- **v2 Fine-tuned `distilbert-base-uncased` (66M, INT8 ONNX, 66.8 MB, CPU-only, 1,220 non-leaking CUAD rows):** **95% Exact Recall**, **97% Precision**, **0.96 F1**, **92% High-Stakes Recall**, **5.0s total on Mac CPU**, **0 Cloudflare calls**.

**Out-of-domain catch (why we didn't blindly replace Llama in production):**
When tested on our 3 synthetic contracts (including a residential lease), the CUAD-trained classifier nailed core commercial clauses (`ip_assignment` 1.00, `non_compete` 0.99, `uncapped_liability` 0.90, `auto_renewal` 0.99) **but** produced out-of-domain false positives on residential leases (e.g., flagging "30 days written notice" on rent increase as `auto_renewal`, and triggering `0.33–0.51` false alarms due to low validation thresholds `0.30–0.38` and lack of cross-task negatives).

**Decision:**
- Ship **v1.1** (`llama-3.3-70b` + tuned prompt + D13 routing fix) as the default production path for mixed/residential contracts.
- Keep **v2 local ONNX classifier** (`copilot/classifier.py`) opt-in (`USE_LOCAL_CLASSIFIER=1`, supporting `only`, `augment`, and `triage` modes) for B2B/commercial contracts and offline evals, with Northflank fallback untouched.
- **Next v2.1 iteration:** retrain with cross-task negatives (so termination/notice clauses teach `auto_renewal` what *not* to flag), raise confidence floor, and add real residential lease clauses before enabling the local classifier by default for tenants.
- Keep scope explicitly **English / US-style contracts**: legal risk is jurisdiction-specific, not just translation.

---

### D15 · v2.1 classifier retrain fixes out-of-domain false lawyer flags; hybrid beats both models individually (2026-12-17)
**Context:** v2.0 hit 0.96 F1 on LegalBench-CUAD but fired noisy out-of-domain false positives on unseen residential leases and SaaS contracts (including sending benign `Premises` and `Confidentiality` clauses to 🔴 *Ask a lawyer*), caused by missing neutral/cross-task negatives and low validation thresholds (`0.30–0.38`).

**What we changed in v2.1 (`training/train_clause_classifier.ipynb`):**
- Added **325 real neutral CUAD clauses** from 5 non-overlapping tasks (`effective_date`, `governing_law`, `insurance`, `audit_rights`, `warranty_duration`) labeled `0` across all 5 heads (still strictly excluding all 102 held-out test documents).
- Added **safe cross-task negatives** (weight `0.5`, e.g. `termination` clauses teach `auto_renewal = 0`).
- Raised the calibration floor from `0.30 → 0.55` (`TARGET_PRECISION = 0.93`) evaluated with neutral validation clauses included — resulting in clean calibrated thresholds of `0.74–0.84` (`val_micro_f1 = 0.9554`, `val_micro_precision = 0.9615`).

**What we measured (`evals/results/20261217-1444-cuad.md` + unseen synthetic contracts):**
- **Out-of-domain (3 unseen synthetic contracts):** BrightPath Freelance went from 3 false positives to **0 false positives (4/4 exact)**. Harbor View Lease dropped from 7 flags to 3; CloudLedger dropped benign `Confidentiality → uncapped_liability`. **False 🔴 Ask a lawyer flags on benign clauses dropped from 3 → 0.**
- **In-domain LegalBench-CUAD (120 unseen clauses):**
  - `classifier` v2.1 alone (5.0s local CPU, 0 Cloudflare calls): **83% Exact Recall**, **98% Precision** (only 1 FP), **0.90 F1**, 75% High-Stakes Recall.
  - **`hybrid` (`v2.1 classifier + llama-3.3-70b`)**: **90% Exact Recall**, **95% Precision** (meets the ≥ 95% guardrail), **0.92 F1**, **86% High-Stakes Exact Recall (89% Any-Flag)**, **85% verified quotes**. Notably, on `ip_assignment`, `hybrid` hit **92% Exact / 100% Any-Flag** — beating both `classifier` v2.1 (58%) and `llama` v1.1 (75%) individually through true model complementarity.

**Trade-off:** Adding neutral negatives and raising thresholds traded 12pp of standalone classifier recall (95% → 83%) to eliminate out-of-domain false lawyer escalations and raise precision to 98%. Pairing v2.1 with `llama-3.3-70b` in `hybrid` mode recovered recall back to 90% while keeping precision at 95% and adding plain-language explanations + lease-category coverage.
