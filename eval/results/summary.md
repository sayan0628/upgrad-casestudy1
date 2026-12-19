# Evaluation summary (holdout, n = 40 records)

Mode: live-openrouter. Intervals are Wilson 95%. Where n is small, one question moves a rate by about 3 points.

## v1 vs v2

| metric | v1 | v2 | n (v1/v2) |
|---|---:|---:|---|
| recall_at_5 | 0.958 [0.83–0.99] | 0.977 [0.85–1.00] | 32/32 |
| precision_at_5 | 0.487 [0.33–0.65] | 0.506 [0.34–0.67] | 32/32 |
| refusal_accuracy | 1.000 [0.61–1.00] | 0.833 [0.44–0.97] | 6/6 |
| false_refusal_rate | 0.290 [0.16–0.47] | 0.032 [0.01–0.16] | 31/31 |
| conflict_escalation_rate | 0.000 [0.00–0.79] | 1.000 [0.21–1.00] | 1/1 |
| tier_leak_rate | 0.000 [0.00–0.66] | 0.000 [0.00–0.66] | 2/2 |
| citation_accuracy | 1.000 [0.91–1.00] | 1.000 [0.94–1.00] | 38/64 |
| hallucination_rate | 0.000 [0.00–0.09] | 0.000 [0.00–0.06] | 38/64 |
| answer_rate | 0.575 [0.42–0.71] | 0.800 [0.65–0.90] | 40/40 |
| deflection_rate | 0.516 [0.35–0.68] | 0.774 [0.60–0.89] | 31/31 |
| p50_latency_ms | 1673 ms | 2601 ms | 40/40 |
| p95_latency_ms | 5255 ms | 5976 ms | 40/40 |

## Ablation (holdout)

| variant | recall@5 | false refusal | deflection |
|---|---:|---:|---:|
| dense only (v1) | 0.958 | 0.290 | 0.516 |
| hybrid, no rerank | 0.958 | 0.290 | 0.581 |
| hybrid + rerank (v2) | 0.977 | 0.032 | 0.774 |

## Failure simulation (offline stub model, n = 40)

| failure | fallback rate | answer rate | citation accuracy | tier leak |
|---|---:|---:|---:|---:|
| none | 0.000 | 0.800 | 1.000 | 0.000 |
| fail_retriever | 1.000 | 0.575 | 1.000 | 0.000 |
| fail_dense | 1.000 | 0.750 | 1.000 | 0.000 |
| slow_llm | 0.800 | 0.800 | 1.000 | 0.000 |
| fail_primary_model | 0.800 | 0.800 | 1.000 | 0.000 |
| fail_all_models | 0.800 | 0.800 | 1.000 | 0.000 |
