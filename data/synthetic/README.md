# Synthetic Corpus

All documents here are synthetic or public. No live customer data is allowed in this folder.

## Layout

```
data/synthetic/
  manuals/     PDF or Markdown manuals and release notes (product, version, published_date)
  wiki/        knowledge pages (product, topic, last_updated)
  tickets/     resolved support tickets (issue, resolution, product, closed_date)
  metadata.csv one row per source document (doc_id, doc_type, product, version, published_date, access_tier, source_path)
```

## Requirements for the corpus

- Target size: about 30–60 documents across the three types (see plan section 23).
- Include at least:
  - a few literal error codes and SKUs (for sparse-retrieval tests)
  - paraphrase targets for the same facts
  - multi-hop questions that need two documents
  - at least 3 product-topics with conflicting values across versions (for the conflict and staleness policy)
  - at least 1 document marked `access_tier: internal` (for the access-tier red-team case)
  - at least 1 document containing an embedded prompt-injection string (for RT-01); mark it clearly in `metadata.csv` as a test fixture
- Every fact used in a golden-set answer must be traceable to a `doc_id`.

## Profiling

After ingestion, record counts per `doc_type`, average chunk tokens per source type, and the number of conflicting topic groups. Save the profile to `eval/results/corpus_profile.md`.
