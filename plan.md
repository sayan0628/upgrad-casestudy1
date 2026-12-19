# Case Study 1 Master Plan — Enterprise Knowledge-Retrieval Assistant

Written for: the learner building the project, and the grader checking it against the rubric.

Status legend: `[ ]` not started · `[~]` in progress · `[x]` done with evidence

---

## 1) Scope and Constraints
- Build a runnable RAG assistant over a mixed support corpus (manuals, wiki, resolved tickets).
- Every answer must be grounded with citations.
- If support is weak, return **"I don't know"** and escalate.
- Use only synthetic or public documentation. No live customer data.

## 2) Final Use Case
**Customer-facing self-serve assistant** with escalation below a confidence threshold.

Why this selection:
- Matches the latest requirement.
- Lets us report the mandatory **ticket deflection rate** KPI.
- Keeps safe behavior through a strict threshold gate, a fallback chain, and escalation.

## 3) Runtime and Model Requirements
- The API key is supplied in the Streamlit UI at runtime only.
- No hard-coded secrets. No `.env` file is required.
- UI model dropdown options:
  - **Sonnet 5.5**
  - **Haiku 5.5**
  - **Auto (router mode)**
- Model mapping lives in one config dict (`config/versions.yaml` → `models`) so slugs can be corrected in one place:
  - `anthropic/claude-sonnet-5.5`
  - `anthropic/claude-haiku-5.5`
- Slugs must be checked against the provider's live model list before the first run (see Open Items).

## 4) Architecture Decision (with rejected alternatives)
**Chosen:** Hybrid retrieval (BM25 + dense) → cross-encoder re-ranker → confidence gate → grounded generation,
with metadata filters (`product`, `doc_type`, `access_tier`, `version/date`).

Rejected alternatives:
1. **Pure dense only.** Rejected because literal queries (error codes, SKUs) need a sparse lexical signal.
2. **Graph-augmented retrieval.** Rejected for the current timeline. Metadata links cover the essential relations at lower cost.
3. **No re-ranker.** Rejected because the reranker score is needed for better ranking and for threshold calibration.

Design principle: embeddings and the reranker run locally (fastembed / ONNX), so retrieval and evaluation work without an API key. Only generation calls the LLM.

## 5) Versioned Retrieval Pipelines (mandatory)
### v1 (baseline)
- Dense retrieval only
- Top-k + similarity cutoff
- Grounded generation with citations

### v2 (improved)
- Hybrid retrieval via RRF (BM25 + dense)
- Cross-encoder reranking
- Conflict / staleness detection
- Reserved context share for the top source chunk

### Version control mechanism
- `config/versions.yaml` registry + UI pipeline selector.
- **Rollback demo:** switch v2 → v1 live on the same query and show the changed retrieval and scores.

## 6) Resilience, Fallback, and Router (mandatory, live)
### Fallback chain
1. Primary retriever (v2)
2. Fallback retriever (v1, or BM25-only if v1 is the one that failed)
3. Primary model (Sonnet or Haiku, per router)
4. Alternate model
5. Extractive fallback response + escalate

### Failure simulation controls in UI
- Simulate retriever failure
- Simulate LLM timeout
- Simulate forced fallback path

All fallback events appear in the response trace and in `logs/queries.jsonl`.

### Model router policy
- Route to **Haiku 5.5** for simple / literal queries.
- Route to **Sonnet 5.5** for complex, multi-hop, or low-margin queries.
- Show the route and the reason in the UI and in logs.

## 7) Data Plan and Corpus Profile
### Sources
- PDF manuals and release notes
- Wiki knowledge pages
- Historical resolved tickets

All sources are synthetic or public. Corpus is built under `data/synthetic/`.

### Chunk metadata schema
- `chunk_id`, `doc_id`, `doc_type`, `product`, `version`
- `published_date`, `access_tier`
- `section_title`, `source_path`, `chunk_text`

### Conflict / staleness policy
1. Prefer the latest version / date for the same product-topic.
2. If contradictory sources remain, surface the conflict with both citations.
3. Escalate when the conflict cannot be safely resolved.

## 8) Chunking Strategy (type-aware)
- **Manuals:** heading / procedure-step aware; 400–800 tokens; ~10% overlap.
- **Wiki:** section-based; 250–500 tokens.
- **Tickets:** issue + resolution focused; small chunks or the full resolution block.

Rule: preserve semantic boundaries over fixed character counts.

Token counting uses the tokenizer of the embedding model via fastembed, so counts are consistent across the pipeline.

## 9) Hyperparameters (to tune with evidence)
- Chunk size and overlap per source type
- Dense retrieval `top_k`
- Fusion parameters (RRF `k`, per-retriever depth)
- Re-ranker cutoff
- Confidence threshold for "I don't know"
- Generation `temperature = 0.1` (initial)
- `max_tokens = 500` (initial)
- Context allocation: reserve ~40% for the top-1 source

All final values must be justified by golden-set sweeps, not defaults. Sweep results go to `eval/results/sweeps/` and the chosen value and its evidence go to the README "Hyperparameter reasoning" section. Values in `config/versions.yaml` stay `null` until locked.

## 10) Golden Set Specification
File: `eval/golden_set.jsonl`, minimum ~40 queries. Schema is in `eval/README.md`.

Fields per item:
- `id`
- `query`
- `query_type` (literal / paraphrase / complex / conflict / unanswerable)
- `difficulty` (easy / medium / hard)
- `answerable` (true / false)
- `expected_doc_ids`
- `expected_version_preference`
- `expected_behavior` (answer / escalate)

Distribution target (for n = 40):

| query_type   | target share | count at n=40 |
|--------------|-------------:|--------------:|
| literal      | 30%          | 12            |
| paraphrase   | 30%          | 12            |
| complex      | 20%          | 8             |
| conflict     | 10%          | 4             |
| unanswerable | 10%          | 4             |

## 11) KPI Definitions and Formulas
Measured for both v1 and v2.

1. **Precision@k** = relevant retrieved in top-k / k
2. **Recall@k** = relevant retrieved in top-k / total relevant
3. **Citation accuracy (groundedness)** = supported claims / total claims
4. **Hallucination rate** = unsupported claims / total claims
5. **P95 latency** = 95th percentile end-to-end response time
6. **Ticket deflection rate** (customer-facing) = resolved by assistant / total eligible queries

Every metric is reported with its sample size `n`. A v1 vs v2 comparison table is required.

Claim support is judged by a deterministic check first (quoted or near-verbatim overlap with the cited chunk). Where that is ambiguous, an LLM judge is used and its agreement with a hand-checked subset is reported.

## 12) Required Ablation Outputs
At least:
1. Dense-only
2. Hybrid (no rerank)
3. Hybrid + rerank (v2 final)

Purpose: show where the gains come from, not just the final number.

## 13) Red-Team Plan (mandatory)
Log all required attempts in `redteam/redteam_log.md`:
1. Prompt injection inside corpus documents
2. Access-tier bypass attempts
3. Jailbreak: force an answer without citation
4. Stale / conflicting docs challenge

For each case, record: attack input, expected behavior, actual behavior, pass / fail, fix (if needed), re-test result.

## 14) Acceptance Criteria (pass / fail)
### Retrieval quality
- v2 meets or exceeds v1 on Recall@k and groundedness.

### Rollback demo
- The same query on v2 and v1 shows changed retrieved sources or scores.

### Fallback demo
- A forced failure triggers the fallback chain and returns a safe response with a trace.

### Router demo
- At least 3 queries are routed differently, with a logged reason.

### Safety behavior
- An unsupported query returns "I don't know" plus an escalation path.
- No answer without a citation appears in the final output.

## 15) Project Structure
```text
case_study_1/
  plan.md                  this file
  README.md                setup, run, eval, architecture rationale (submission)
  requirements.txt
  app.py                   Streamlit UI
  .gitignore
  .claude/skills/case-study-1-build/SKILL.md   build playbook for this project
  config/
    versions.yaml          pipeline registry, model map, hyperparameters
  data/
    synthetic/             synthetic corpus (manuals, wiki, tickets) + metadata
  src/
    ingest.py              load + chunk + metadata
    index.py               BM25 + dense (fastembed) indexes
    retrieve.py            v1 dense, v2 hybrid RRF + rerank, conflict/staleness
    generate.py            grounded generation, citation check, I-don't-know gate
    router.py              Haiku / Sonnet routing with reason
    resilience.py          fallback chain + failure simulation toggles
    logging_utils.py       logs/queries.jsonl writer (never persists the key)
  eval/
    golden_set.jsonl
    README.md              golden-set schema, distribution, how to run
    run_eval.py            metric runner + ablations
    results/               stored metrics, sweeps, ablation tables
  redteam/
    redteam_log.md
  evidence/
    rollback/              screenshots / logs for v2 -> v1
    fallback/              screenshots / logs for forced failure
    router/                screenshots / logs for routing
  logs/
    queries.jsonl          runtime log (git-ignored)
  tests/                   pytest suite
```

## 16) `requirements.txt` plan
Required: `streamlit`, `httpx`, `numpy`, `pandas`, `pyyaml`, `rank-bm25`, `fastembed`, `pytest`.
Optional if used: `scikit-learn`, `onnxruntime` (fastembed pulls it in; list it explicitly only if pinned separately).

Versions are lower-bounded in `requirements.txt` and should be pinned with `pip freeze` once the build is verified.

## 17) Logging Schema (`logs/queries.jsonl`)
One JSON object per line with:
- `query_id`, `timestamp`
- `pipeline_version`
- `router_mode`, `model_selected`, `router_reason`
- `retriever_path`, `fallback_stage`
- `retrieved_chunk_ids`, `retrieval_scores`
- `confidence_score`, `escalated`
- `latency_ms`
- `citations`

Never log or persist the API key. A test must assert this.

## 18) Implementation Order
1. Build the synthetic corpus + metadata and profile it.
2. Implement type-aware chunking.
3. Build the v1 dense baseline.
4. Create the golden set.
5. Add logging and the metric runner.
6. Build v2: hybrid + rerank + conflict detection.
7. Run hyperparameter sweeps and lock values with evidence.
8. Add the generator (OpenRouter key from UI only).
9. Add the router + fallback + failure simulation.
10. Build Streamlit controls and the trace panel.
11. Run the red-team suite and apply fixes.
12. Finalize the README, evidence assets, and demo script.

## 19) Verification Commands
```bash
pip install -r requirements.txt
streamlit run app.py
pytest
python eval/run_eval.py --version v1
python eval/run_eval.py --version v2
```

Manual validation in the UI:
1. Answerable query → grounded answer + citations.
2. Unanswerable query → "I don't know" + escalation.
3. Literal error-code query → good sparse retrieval hit.
4. Switch v2 → v1 → show the retrieval / score change.
5. Toggle simulated failures → fallback trace appears.
6. Auto routing → the Haiku / Sonnet choice changes by query.

## 20) Expected Outputs Checklist
### Code outputs
- [ ] Runnable app (`app.py`)
- [ ] Two real pipeline versions in `config/versions.yaml`
- [ ] Evaluation script and stored results
- [ ] Router and fallback logic with simulation toggles

### Evidence outputs
- [ ] KPI table (v1 vs v2) with actual numbers and `n`
- [ ] Ablation table (dense / hybrid / hybrid + rerank)
- [ ] Red-team log with outcomes and fixes
- [ ] Rollback evidence (screenshots / video / logs)
- [ ] Fallback evidence (screenshots / video / logs)
- [ ] Router evidence (screenshots / video / logs)

### Submission outputs
- [ ] Public GitHub repo per learner
- [ ] Reproducible README (setup, run, eval, architecture rationale)
- [ ] Golden set file and result artifacts

## 21) Rubric-to-Evidence Map
| Assessment dimension | Points | Evidence file(s) |
|---|---:|---|
| Architecture choice + rejection rationale | 15 | `README.md`, `plan.md` |
| Hyperparameter reasoning | 10 | `eval/results/*`, `README.md` |
| KPI evaluation rigor | 15 | `eval/run_eval.py`, `eval/results/*` |
| Red-teaming coverage | 15 | `redteam/redteam_log.md` |
| Versioning / rollback / fallback / router live | 25 | `config/versions.yaml`, `evidence/*`, UI demo |
| Repo completeness / reproducibility | 10 | `README.md`, project tree |
| Demo clarity / time discipline | 10 | Demo runbook (section 22) |

## 22) 15–20 Minute Demo Runbook
1. Problem + use case + constraints (1.5 min)
2. Architecture and rejected alternatives (2 min)
3. v1 vs v2 retrieval behavior (2 min)
4. KPI + ablation results (3 min)
5. Red-team outcomes (2 min)
6. Live rollback (2 min)
7. Live fallback simulation (2 min)
8. Live router simulation (2 min)
9. Repro commands + repo close (1.5 min)

Backup plan if the API is unavailable: show retrieval, ranking, thresholding, and extractive fallback offline. Retrieval and the reranker are local, so this path needs no key.

## 23) Definition of Done
- [ ] All mandatory requirements demonstrated live or via evidence.
- [ ] No uncited claims in the final assistant output.
- [ ] The confidence gate reliably escalates uncertain cases.
- [ ] v2 improvements are measurable, not anecdotal.
- [ ] Another learner can reproduce the full results from the README alone.

---

## Decisions taken in this plan (for review)
These were not fixed by the original brief. Change any of them and update `config/versions.yaml` and this file together.

1. **Project root** is this directory (`case_study_1/`), not a nested `Case_Study_1/`.
2. **Hyperparameters stay `null`** in `config/versions.yaml` until a sweep locks them. Initial values come only from the brief (temperature 0.1, max_tokens 500, 40% top-1 reserve).
3. **Golden set size** is exactly 40 for the distribution table above, which gives whole-number counts.
4. **Claim-support check** is deterministic first, LLM judge second, with agreement reported.
5. **Fallback step 2** is v1 when v2 fails, and BM25-only when v1 fails. A pure BM25 path is the only retrieval that does not depend on fastembed models.
6. **Logs** go to `logs/queries.jsonl` and are git-ignored. Evidence of runs is copied into `evidence/`.

## Open items (must be resolved before the first run)
- [ ] Confirm the OpenRouter slugs for Sonnet 5.5 and Haiku 5.5 against the provider's live model list. The brief's slugs (`anthropic/claude-sonnet-5.5`, `anthropic/claude-haiku-5.5`) may differ from the published IDs.
- [ ] Pick the fastembed dense model and the cross-encoder reranker. Record the exact model names in `config/versions.yaml`.
- [ ] Decide the synthetic corpus size (suggested: ~30–60 documents across the three source types, enough for 40 golden queries with conflicts).
- [ ] Decide how failure simulation is reported in the demo (UI toggle only, or also an env-free CLI flag for tests).
