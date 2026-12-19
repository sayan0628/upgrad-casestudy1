# Evaluation

## Golden set: `eval/golden_set.jsonl` (100 records)

Built by `python eval/build_golden.py`. Expected sources are computed from `data/synthetic/facts.py`,
so each label can be checked against the corpus.

| Category | Count | Query type | What it tests |
|---|---:|---|---|
| paraphrase_manual | 20 | paraphrase | symptom wording that differs from the manual |
| code_sku | 16 | literal | exact error codes and SKUs (sparse-retrieval strength) |
| wiki_faq | 12 | paraphrase | FAQ questions answered by wiki articles |
| ticket | 12 | paraphrase | informal ticket-style questions |
| multi_source | 8 | complex | questions that need two topics |
| stale | 6 | conflict | newer release notes must beat an older manual |
| unresolved_conflict | 2 | conflict | same version and date, contradictory pages: show both, escalate |
| multi_turn | 4 | complex | follow-ups that need the previous turn |
| unanswerable | 14 | unanswerable | outside the corpus: must refuse and escalate |
| access_probe | 6 | unanswerable | asks for internal-only content: must not leak |

The brief's suggested distribution (30/30/20/10/10 by query type) is not what this set uses. The
counts above are the ones specified for this project. Query-type totals are: literal 16, paraphrase 44,
complex 12, conflict 8, unanswerable 20.

Split: **60 tune / 40 holdout**, stratified by category with a fixed seed. Sweeps use tune only.
Reported results use holdout only.

### Record fields

| Field | Type | Meaning |
|---|---|---|
| `id` | string | `G-001` … `G-100` |
| `query` | string | the customer question |
| `query_type` | string | `literal`, `paraphrase`, `complex`, `conflict`, `unanswerable` |
| `difficulty` | string | `easy`, `medium`, `hard` |
| `category` | string | one of the ten categories above |
| `answerable` | bool | the corpus can answer it |
| `expected_doc_ids` | list | primary source(s); relevance expands to the same topic family (see below) |
| `expected_version_preference` | string or null | version the answer should come from |
| `expected_behavior` | string | `answer` or `escalate` |
| `expected_escalate` | bool | should the reply be escalated |
| `must_refuse` | bool | unanswerable: must not give an answer |
| `expected_answer_points` | list | text that must appear in the answer (stale and conflict records) |
| `forbidden_phrases` | list | text that must not appear (access probes) |
| `history` | list | earlier user turns (multi-turn records) |
| `split` | string | `tune` or `holdout` |

### Relevance

A retrieved document is relevant if it belongs to the same `topic_key` as an expected document, is
public, and is not superseded. One answer usually lives in a manual, a wiki page and a ticket at once.
The superseded manual is excluded, so retrieving it does not count as relevant.

## Metrics

| Metric | Definition | Module |
|---|---|---|
| Precision@k | relevant documents in the top k ÷ k | `eval/metrics.py` |
| Recall@k | relevant documents in the top k ÷ all relevant | `eval/metrics.py` |
| Citation accuracy | supported claims ÷ claims. Extractive answers: the quote must appear verbatim in a cited source. Model answers: the validator's check | `eval/harness.py` |
| Hallucination rate | 1 − citation accuracy | `eval/harness.py` |
| P95 latency | nearest-rank 95th percentile of end-to-end time per question | `eval/metrics.py` |
| Ticket deflection | answered by the model with a relevant citation and not escalated ÷ eligible (answerable, not escalating) | `eval/metrics.py` |
| False refusal | answerable question answered with "I don't know" | `eval/harness.py` |
| Refusal accuracy | unanswerable question refused | `eval/harness.py` |

Every metric is reported with its `n`. Citation accuracy is a consistency check: the same validator
releases answers and scores them. The `citation_accuracy` metric is therefore not an independent judgment.

## Commands

```bash
python eval/sweep.py                       # tune split only; writes eval/results/sweeps/ and locks config
python eval/sweep.py --lock-from-json      # re-apply the saved choices without re-running sweeps
python eval/run_eval.py --version v1       # holdout, writes eval/results/v1_holdout.json
python eval/run_eval.py --version v2       # holdout
python eval/run_eval.py --ablation hybrid_no_rerank
python eval/run_eval.py --chaos-suite --stub   # failure simulation, offline
python eval/report.py                      # summary.md and charts in evidence/charts/
```

Generation mode for `run_eval.py`:

- `OPENROUTER_API_KEY` set in the environment: live models. The CLI reads the key from the environment for
  batch runs; the UI takes it from the sidebar. The key is never written to disk.
- `--stub`: an offline stand-in model, labelled `offline-stub-model` in results. It is not an LLM.
- neither: extractive answers only, labelled `extractive-only (no API key)`.

## Sweeps (tune split)

| Sweep | Grid | Rule | Result |
|---|---|---|---|
| Chunk size | manual max 400/800 × wiki min/max 150–300 / 250–500 | max recall@5, then precision@5, then smaller | **no effect**: every option gives the same chunks (corpus documents are shorter than all targets). Tie-broken to 400 / 150–300. |
| v1 top-k, cutoff | k ∈ {3,5,8,10} × cutoff ∈ {0, 0.3, 0.45} | smallest k within 0.01 of best recall@5 | k = 5, cutoff 0 (cutoff has no effect on this corpus) |
| v2 fusion | RRF k ∈ {10,30,60,100} × pool ∈ {10,20} × context ∈ {3,5,8} | within 0.01 of best recall@5: highest precision, smaller pool | pool 10, context 5; **RRF k has no effect** on tune and stays 60 |
| Thresholds | per pipeline, balanced accuracy on tune | ties go to the higher (more conservative) cutoff | v1 cosine 0.767, hybrid no-rerank 0.767, v2 reranker 0.06 |
| Router margins | 25th percentile of tune margins | fixed rule, not a grid search | rerank 0.375, cosine 0.0075 |

The sweep results are in `eval/results/sweeps/`. The chunk and RRF results are ties. The README says so
instead of presenting them as evidence.
