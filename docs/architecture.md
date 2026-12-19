# Architecture

Hybrid retrieval (BM25 + dense) → cross-encoder reranker → confidence gate → grounded generation,
with an access-tier filter applied before any scoring. Local models (fastembed, ONNX) handle retrieval.
The OpenRouter key is needed only for generation.

```mermaid
flowchart TB
    subgraph OFFLINE["OFFLINE: build once"]
        direction LR
        C["Synthetic corpus<br/>manuals · wiki · tickets"] --> I["Ingest<br/>type-aware chunking<br/>metadata: codes, SKUs, versions"]
        I --> X[("Index .index/<br/>dense vectors · BM25 · chunk metadata")]
    end

    subgraph ONLINE["ONLINE: per question"]
        UI["Streamlit UI<br/>key · model · pipeline v1/v2 · chaos switches"] --> A["1. Query analysis<br/>identifiers · risk · injection scan · follow-up rewrite"]
        A --> T["2. Tier filter<br/>customer: public only, before scoring"]
        T --> R{"3. Retriever<br/>v1 dense · v2 hybrid+rerank"}
        X -. read .-> R
        R -- "failure or 3 s timeout" --> FB["Fallback chain<br/>v2 → v1 → BM25-only"]
        FB --> R
        R --> CF["4. Conflict policy<br/>newer version wins · unresolved → both shown"]
        CF --> G{"5. Confidence gate<br/>score ≥ threshold ?"}
        G -- "no" --> REF["I don't know<br/>+ escalation ticket<br/>(no LLM call)"]
        G -- "unresolved conflict" --> CONF["Both sources shown<br/>+ escalation"]
        G -- "yes" --> RT["6. Router<br/>Haiku 5.5 · Sonnet 5.5 · reason logged"]
        RT --> GEN["7. Grounded generation<br/>sources labelled S1..Sn<br/>untrusted-data delimiters, JSON output"]
        GEN --> V{"8. Citation check<br/>every sentence cited · numbers in source · overlap"}
        V -- "fail" --> REG["one stricter regeneration"]
        REG --> V
        V -- "still fails, or model errors" --> EX["Extractive excerpt<br/>+ escalation"]
        GEN -. "primary model error or timeout" .-> ALT["alternate model"]
        ALT --> V
        V -- "pass" --> OUT["Cited answer"]
        REF --> LOG
        CONF --> LOG
        EX --> LOG
        OUT --> LOG["9. JSONL log<br/>stage latency · sources · scores · route · fallback · version"]
    end

    subgraph EVAL["EVALUATION (offline)"]
        GS["golden_set.jsonl<br/>100 records · 60 tune / 40 holdout"] --> RUN["eval/run_eval.py"]
        RUN --> RES["eval/results/*.json<br/>KPIs with n"]
        RES --> REP["eval/report.py<br/>charts + summary"]
        RES --> UI
        SW["eval/sweep.py<br/>tune split only"] --> CFG[("config/versions.yaml<br/>locked values")]
    end

    CFG --> R
    CFG --> G
    CFG --> RT
```

## Decisions and rejected alternatives

| Decision | Chosen | Rejected | Why |
|---|---|---|---|
| Retrieval | Hybrid BM25 + dense, fused with RRF | Pure dense | Exact error codes and SKUs (E-4021, NW-S50-4TB) need lexical matching. |
| | | Graph-augmented | Metadata links (product, topic key, version) cover the relations we need at a fraction of the build cost. |
| Re-ranking | Cross-encoder (MiniLM, local) | None | The reranker score is the signal the "I don't know" gate is calibrated on. Without it the gate fails (see the no-rerank ablation). |
| Vector store | numpy matrix persisted as `.npy` | Vector DB | About 70 chunks now (a few thousand at scale). A DB adds a server and no benefit yet. |
| Orchestration | Plain Python | LangChain / LlamaIndex | Every stage stays explicit and testable, and the fallback chain is visible in code. |
| Gate | Calibrated threshold on the reranker score | LLM self-assessed confidence | A model's own confidence is not calibrated. The threshold is fitted on the tune split. |
| Model access | `httpx` to OpenRouter with explicit timeouts and one retry | SDK | Timeouts, failures and retries stay under our control, so the fallback chain can be exercised. |
