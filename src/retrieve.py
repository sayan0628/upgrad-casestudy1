"""Retrieval: v1 (dense), v2 (BM25 + dense -> RRF -> cross-encoder rerank), BM25-only fallback.

Also holds the conflict/staleness policy:
  1. Same product-topic, different versions -> prefer the latest version (then date).
     The older source is dropped from context and the newer one is promoted in.
  2. Same version and date but contradictory text -> unresolved. Both sources are
     returned so the caller can show both citations and escalate.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.config import PipelineConfig
from src.index import Index, Embedder, Reranker, content_tokens, passage_text, tokenize

VERSIONED_TYPES = {"manual", "release_notes", "wiki"}


@dataclass
class Candidate:
    chunk: dict[str, Any]
    score: float                  # the score this pipeline uses for ranking
    dense: float | None = None    # cosine similarity
    bm25: float | None = None
    rrf: float | None = None
    rerank: float | None = None
    promoted: bool = False        # True if added by the conflict policy, not by retrieval


@dataclass
class RetrievalResult:
    pipeline_used: str            # "v1", "v2", "bm25_only"
    candidates: list[Candidate]
    confidence: float | None      # value compared against the pipeline's threshold
    margin: float | None          # top1 minus top2 on the pipeline's score
    notes: list[str] = field(default_factory=list)


@dataclass
class ConflictResult:
    candidates: list[Candidate]
    unresolved: bool
    superseded: list[str]
    notes: list[str]
    conflict_doc_ids: list[str]


def rrf_fuse(rankings: list[list[int]], k: int) -> dict[int, float]:
    """Reciprocal rank fusion: score(d) = sum over lists of 1 / (k + rank), rank starting at 1."""
    scores: dict[int, float] = {}
    for ranked in rankings:
        for rank, idx in enumerate(ranked, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return scores


class Retriever:
    def __init__(self, index: Index, embedder: Embedder, reranker: Reranker | None):
        self.index = index
        self.embedder = embedder
        self.reranker = reranker
        self._versioned_by_key: dict[str, list[int]] = {}
        for i, c in enumerate(index.chunks):
            if c["doc_type"] in VERSIONED_TYPES and c["version"] not in ("n/a", ""):
                self._versioned_by_key.setdefault(c["topic_key"], []).append(i)

    # ---- helpers -------------------------------------------------------------
    def _query_vec(self, query: str) -> np.ndarray:
        return self.embedder.embed_query(query)

    def _dense_scores(self, qv: np.ndarray, mask: np.ndarray) -> np.ndarray:
        scores = self.index.embeddings @ qv
        return np.where(mask, scores, -np.inf)

    def _bm25_scores(self, query: str, identifiers: list[str], mask: np.ndarray) -> np.ndarray:
        q_tokens = tokenize(query)
        for ident in identifiers:  # exact identifiers are boosted: counted three times
            q_tokens += tokenize(ident) * 2
        scores = np.asarray(self.index.bm25.get_scores(q_tokens), dtype=float)
        return np.where(mask, scores, -np.inf)

    @staticmethod
    def _top(scores: np.ndarray, n: int) -> list[int]:
        order = np.argsort(-scores)
        return [int(i) for i in order[:n] if np.isfinite(scores[i])]

    # ---- pipelines -----------------------------------------------------------
    def run_dense(self, query: str, mask: np.ndarray, pc: PipelineConfig) -> RetrievalResult:
        """v1: dense top-k with a similarity cutoff."""
        qv = self._query_vec(query)
        scores = self._dense_scores(qv, mask)
        top = self._top(scores, pc.top_k_context)
        cands = [Candidate(self.index.chunks[i], float(scores[i]), dense=float(scores[i]))
                 for i in top if scores[i] >= (pc.similarity_cutoff or -1.0)]
        conf = float(scores[top[0]]) if top else None
        margin = float(scores[top[0]] - scores[top[1]]) if len(top) > 1 else None
        return RetrievalResult("v1", cands, conf, margin)

    def run_hybrid(self, query: str, identifiers: list[str], mask: np.ndarray,
                   pc: PipelineConfig) -> RetrievalResult:
        """v2: BM25 + dense -> RRF fusion -> optional cross-encoder rerank."""
        qv = self._query_vec(query)
        dense = self._dense_scores(qv, mask)
        bm25 = self._bm25_scores(query, identifiers, mask)
        bm25_top = [i for i in self._top(bm25, pc.bm25_top_n) if bm25[i] > 0]
        dense_top = self._top(dense, pc.dense_top_n)

        rrf = rrf_fuse([bm25_top, dense_top], pc.rrf_k)
        fused = sorted(rrf, key=lambda i: -rrf[i])[: pc.fused_top_k]
        if not fused:
            return RetrievalResult("v2", [], None, None)

        texts = [passage_text(self.index.chunks[i]) for i in fused]
        if pc.rerank:
            if self.reranker is None:
                raise RuntimeError("reranker not loaded")
            rr = self.reranker.score(query, texts)
            order = sorted(range(len(fused)), key=lambda j: -rr[j])
            ranked = [fused[j] for j in order]
            rerank_of = {fused[j]: rr[j] for j in range(len(fused))}
            conf = rr[order[0]]
            margin = rr[order[0]] - rr[order[1]] if len(order) > 1 else None
            score_of = lambda i: rerank_of[i]  # noqa: E731
        else:
            cos_of = {i: float(dense[i]) for i in fused}
            ranked = sorted(fused, key=lambda i: -cos_of[i])
            conf = cos_of[ranked[0]]
            margin = cos_of[ranked[0]] - cos_of[ranked[1]] if len(ranked) > 1 else None
            score_of = lambda i: cos_of[i]  # noqa: E731

        cands = []
        for i in ranked[: pc.top_k_context]:
            cands.append(Candidate(
                self.index.chunks[i], float(score_of(i)),
                dense=float(dense[i]) if np.isfinite(dense[i]) else None,
                bm25=float(bm25[i]) if np.isfinite(bm25[i]) else None,
                rrf=float(rrf[i]),
                rerank=float(rerank_of[i]) if pc.rerank else None))
        return RetrievalResult("v2", cands, float(conf), float(margin) if margin is not None else None)

    def run_bm25_only(self, query: str, identifiers: list[str], mask: np.ndarray,
                      pc: PipelineConfig) -> RetrievalResult:
        """Last-resort retriever. Confidence = share of query content terms found in the top chunk."""
        bm25 = self._bm25_scores(query, identifiers, mask)
        top = [i for i in self._top(bm25, pc.top_k_context) if bm25[i] > 0]
        cands = [Candidate(self.index.chunks[i], float(bm25[i]), bm25=float(bm25[i])) for i in top]
        q_terms = content_tokens(query)
        if not top or not q_terms:
            return RetrievalResult("bm25_only", cands, 0.0, None)
        best = content_tokens(passage_text(self.index.chunks[top[0]]))
        coverage = len(q_terms & best) / len(q_terms)
        margin = float(bm25[top[0]] - bm25[top[1]]) if len(top) > 1 else None
        return RetrievalResult("bm25_only", cands, float(coverage), margin)


def _vkey(version: str) -> tuple[int, ...]:
    return tuple(int(x) for x in version.lstrip("v").split("."))


def resolve_conflicts(cands: list[Candidate], retriever: Retriever, mask: np.ndarray,
                      enabled: bool, scope_top_n: int = 2) -> ConflictResult:
    """Apply the staleness and conflict policy to retrieved candidates.

    Only conflict groups that appear among the top `scope_top_n` candidates are active.
    Without this, an unrelated contradiction that ranks fifth would turn a clear question
    into a conflict answer."""
    if not enabled:
        return ConflictResult(cands, False, [], [], [])
    index = retriever.index
    keys = {c.chunk["topic_key"] for c in cands[:scope_top_n] if c.chunk["doc_type"] in VERSIONED_TYPES}
    out = list(cands)
    notes: list[str] = []
    superseded: list[str] = []
    unresolved = False
    conflict_ids: list[str] = []
    for key in sorted(keys):
        group_idx = [i for i in retriever._versioned_by_key.get(key, []) if mask[i]]
        if len({index.chunks[i]["doc_id"] for i in group_idx}) < 2:
            continue
        group = [index.chunks[i] for i in group_idx]
        newest = max(group, key=lambda c: (_vkey(c["version"]), c["published_date"]))
        newest_key = (_vkey(newest["version"]), newest["published_date"])
        ties = [c for c in group if (_vkey(c["version"]), c["published_date"]) == newest_key]
        ties_docs = {c["doc_id"] for c in ties}
        texts = {c["chunk_text"] for c in ties}
        if len(ties_docs) > 1 and len(texts) > 1:
            # Same version and date, contradictory text: cannot be resolved safely.
            unresolved = True
            conflict_ids.extend(sorted(ties_docs))
            for i in group_idx:
                c = index.chunks[i]
                if c["doc_id"] in ties_docs and not any(x.chunk["chunk_id"] == c["chunk_id"] for x in out):
                    out.append(Candidate(c, out[0].score if out else 0.0, promoted=True))
            notes.append(f"Conflict on '{key}': {', '.join(sorted(ties_docs))} disagree at the same version and date.")
            continue
        older = [c for c in group if (_vkey(c["version"]), c["published_date"]) < newest_key]
        if older:
            older_ids = {c["doc_id"] for c in older}
            # Keep the newest source. Drop older ones and promote newest chunks if missing.
            base_score = max((x.score for x in out if x.chunk["doc_id"] in older_ids), default=0.0)
            out = [x for x in out if x.chunk["doc_id"] not in older_ids]
            for c in ties:
                if not any(x.chunk["chunk_id"] == c["chunk_id"] for x in out):
                    out.append(Candidate(c, base_score, promoted=True))
            superseded.extend(sorted(older_ids))
            notes.append(
                f"Superseded source(s) {', '.join(sorted(older_ids))} ignored; "
                f"using {newest['doc_id']} ({newest['version']}, {newest['published_date']}).")
    return ConflictResult(out, unresolved, superseded, notes, sorted(set(conflict_ids)))
