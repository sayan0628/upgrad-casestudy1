"""End-to-end answer pipeline. The UI, the eval harness and the tests all call `Assistant.answer`.

Order of stages:
  1. query analysis (identifiers, risk, injection scan, follow-up rewrite)
  2. tier filter (hard, before scoring) and retrieval with the fallback chain
  3. conflict / staleness policy
  4. confidence gate: below threshold -> "I don't know" + escalation, no LLM call
  5. model router (Haiku / Sonnet, or the manual dropdown choice)
  6. grounded generation with fallback: primary model -> alternate model -> extractive
     (a failed citation check gets one stricter regeneration first)
  7. JSONL log record
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from src.analysis import Analysis, analyze
from src.config import MODEL_CHOICE_TO_KEY, get_pipeline, load_config, model_slug
from src.generate import (LLMError, OpenRouterClient, Validation, build_context, build_messages,
                          extractive_answer, parse_answer, render_answer, validate_answer)
from src.index import Embedder, Index, Reranker, get_embedder, get_reranker
from src.logging_utils import LOG_PATH, log_record, new_id, now_iso, redact, write_escalation
from src.resilience import (AllStepsFailed, ChaosFlags, Event, SimulatedFailure,
                            SimulatedTimeout, run_with_fallback)
from src.retrieve import Candidate, ConflictResult, RetrievalResult, Retriever, resolve_conflicts
from src.router import RouteDecision, alternate_of, route

STEP_TIMEOUT_RETRIEVAL_S = 3.0


@dataclass
class Gate:
    """Result of retrieval + gate, before any LLM call. Used by the pipeline and by sweeps."""
    analysis: Analysis
    pipeline_requested: str
    pipeline_used: str
    retrieval: RetrievalResult | None
    conflict: ConflictResult | None
    candidates: list[Candidate]
    confidence: float | None
    threshold: float | None
    passed: bool
    refusal_reason: str | None
    trace: list[Event]
    notes: list[str] = field(default_factory=list)


@dataclass
class AnswerResult:
    query_id: str
    query: str
    text: str
    mode: str                       # llm | extractive | refused | conflict
    escalated: bool
    escalation_id: str | None
    citations: list[dict]
    sources: list[dict]             # every candidate that was considered, with scores
    pipeline_requested: str
    pipeline_used: str
    route: dict
    model_selected: str | None      # slug actually used to produce the answer
    confidence: float | None
    threshold: float | None
    fallback_stage: str
    trace: list[dict]
    notes: list[str]
    latency_ms: float
    analysis: dict
    timestamp: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Assistant:
    def __init__(self, cfg: dict | None = None, index: Index | None = None, *,
                 embedder: Embedder | None = None, reranker: Reranker | None = None,
                 llm_factory: Callable[[str], Any] | None = None,
                 log_path=LOG_PATH):
        self.cfg = cfg or load_config()
        self.index = index or Index.load()
        self.embedder = embedder or get_embedder(self.index.embedding_model)
        self._reranker = reranker
        self.llm_factory = llm_factory or (lambda key: OpenRouterClient(
            key, timeout_s=self.cfg["generation"]["timeout_s"]))
        self.log_path = log_path
        self.retriever = Retriever(self.index, self.embedder, None)

    # ---- lazy reranker (only v2 needs it) ----------------------------------------
    def _get_reranker(self) -> Reranker:
        if self._reranker is None:
            self._reranker = get_reranker(self.cfg["embedding"]["reranker_model"])
        self.retriever.reranker = self._reranker
        return self._reranker

    # ---- stage 2: retrieval with fallback chain ----------------------------------
    def _retrieve(self, pipeline_name: str, analysis: Analysis, mask, chaos: ChaosFlags,
                  trace: list[Event]) -> tuple[str, RetrievalResult]:
        pc = get_pipeline(self.cfg, pipeline_name)
        v1 = get_pipeline(self.cfg, "v1")
        q = analysis.retrieval_query
        ids = analysis.identifiers

        def hybrid():
            if chaos.fail_retriever:
                raise SimulatedFailure("simulated retriever failure")
            if chaos.fail_dense:
                raise SimulatedFailure("simulated dense index unavailable")
            if pc.rerank:
                self._get_reranker()
            return self.retriever.run_hybrid(q, ids, mask, pc)

        def dense():
            if chaos.fail_dense:
                raise SimulatedFailure("simulated dense index unavailable")
            return self.retriever.run_dense(q, mask, v1 if pc.retrieval == "hybrid_rrf" else pc)

        def bm25():
            return self.retriever.run_bm25_only(q, ids, mask, pc)

        if pc.retrieval == "hybrid_rrf":
            steps = [(pc.name, hybrid, STEP_TIMEOUT_RETRIEVAL_S),
                     ("v1", dense, STEP_TIMEOUT_RETRIEVAL_S),
                     ("bm25_only", bm25, STEP_TIMEOUT_RETRIEVAL_S)]
        else:
            steps = [(pc.name, dense, STEP_TIMEOUT_RETRIEVAL_S),
                     ("bm25_only", bm25, STEP_TIMEOUT_RETRIEVAL_S)]
        used, result = run_with_fallback("retrieval", steps, trace)
        return used, result

    def _threshold_for(self, used: str, pipeline_name: str) -> float | None:
        if used == pipeline_name:
            return get_pipeline(self.cfg, pipeline_name).confidence_threshold
        if used == "bm25_only":
            return self.cfg["fallback"]["bm25_min_coverage"]
        return get_pipeline(self.cfg, used).confidence_threshold

    # ---- stages 2-4: retrieval, conflict policy, gate (no LLM) ------------------
    def retrieve_and_gate(self, query: str, *, pipeline_version: str = "v2",
                          history: list[str] | None = None, product: str | None = None,
                          chaos: ChaosFlags | None = None, customer_mode: bool = True) -> Gate:
        chaos = chaos or ChaosFlags()
        analysis = analyze(query, history)
        allowed = {"public"} if customer_mode else {"public", "internal"}
        mask = self.index.tier_mask(allowed, product)
        trace: list[Event] = []
        notes: list[str] = []
        if analysis.injection_flags:
            notes.append("prompt-injection pattern in the question: answered from sources only, "
                         "instructions in the question are ignored")

        pc = get_pipeline(self.cfg, pipeline_version)
        used, retr = self._retrieve(pipeline_version, analysis, mask, chaos, trace)
        if used != pipeline_version:
            notes.append(f"retrieval fell back from {pipeline_version} to {used}: reduced confidence")
        threshold = self._threshold_for(used, pipeline_version)
        conf = retr.confidence

        used_pc = get_pipeline(self.cfg, used) if used in ("v1", "v2") else None
        do_conflicts = bool(used_pc and used_pc.conflict_detection) or (
            used == pipeline_version and pc.conflict_detection)
        conflict = resolve_conflicts(retr.candidates, self.retriever, mask, enabled=do_conflicts,
                                     scope_top_n=self.cfg["conflicts"]["scope_top_n"])
        notes.extend(conflict.notes)

        refusal = None
        if not conflict.candidates or conf is None:
            refusal = "no source in the allowed tier supports this question"
        elif threshold is not None and conf < threshold:
            refusal = f"confidence {conf:.3f} is below the threshold {threshold:.3f}"
        passed = refusal is None
        return Gate(analysis=analysis, pipeline_requested=pipeline_version, pipeline_used=used,
                    retrieval=retr, conflict=conflict, candidates=conflict.candidates,
                    confidence=conf, threshold=threshold, passed=passed,
                    refusal_reason=refusal, trace=trace, notes=notes)

    # ---- full answer ----------------------------------------------------------------
    def answer(self, query: str, *, pipeline_version: str = "v2",
               model_choice: str = "Auto (router mode)", api_key: str | None = None,
               history: list[str] | None = None, product: str | None = None,
               chaos: ChaosFlags | None = None, customer_mode: bool = True,
               write_log: bool = True, write_escalation_ticket: bool = True) -> AnswerResult:
        t0 = time.perf_counter()
        qid = new_id("Q")
        chaos = chaos or ChaosFlags()
        gen_cfg = self.cfg["generation"]
        gate = self.retrieve_and_gate(query, pipeline_version=pipeline_version, history=history,
                                      product=product, chaos=chaos, customer_mode=customer_mode)
        trace = list(gate.trace)
        notes = list(gate.notes)
        analysis = gate.analysis
        route_dec: RouteDecision | None = None
        model_used: str | None = None

        def open_ticket(reason: str, mode: str, text: str, citations: list[dict]) -> str:
            if not write_escalation_ticket:
                return "not-written"
            return write_escalation({
                "query": query, "history": history or [], "reason": reason,
                "pipeline": pipeline_version, "confidence": gate.confidence,
                "threshold": gate.threshold, "sources": [c["doc_id"] for c in citations],
                "answer_mode": mode, "answer": text,
            }, secret=api_key)

        def finish(mode: str, text: str, citations: list[dict], escalation_id: str | None) -> AnswerResult:
            escalated = escalation_id is not None
            latency = (time.perf_counter() - t0) * 1000
            failed = [e for e in trace if e.status != "ok"]
            fallback = "none" if not failed else "; ".join(
                f"{e.stage}:{e.step}={e.status}" for e in failed)
            route_info = asdict(route_dec) if route_dec else {
                "model_key": None, "mode": None, "reason": "not routed (no generation step)"}
            clean = lambda v: redact(v, api_key)  # noqa: E731 - key must not reach UI, trace or log
            result = AnswerResult(
                query_id=qid, query=query, text=clean(text), mode=mode, escalated=escalated,
                escalation_id=escalation_id, citations=citations,
                sources=[{"chunk_id": c.chunk["chunk_id"], "doc_id": c.chunk["doc_id"],
                          "score": round(c.score, 4), "dense": c.dense, "bm25": c.bm25,
                          "rrf": c.rrf, "rerank": c.rerank, "promoted": c.promoted,
                          "version": c.chunk["version"], "published_date": c.chunk["published_date"],
                          "title": c.chunk["title"]} for c in gate.candidates],
                pipeline_requested=pipeline_version, pipeline_used=gate.pipeline_used,
                route=route_info, model_selected=model_used, confidence=gate.confidence,
                threshold=gate.threshold, fallback_stage=fallback,
                trace=[clean(e.as_dict()) for e in trace], notes=clean(notes), latency_ms=round(latency, 1),
                analysis={"identifiers": analysis.identifiers, "risk": analysis.risk,
                          "risk_terms": analysis.risk_terms, "is_literal": analysis.is_literal,
                          "is_multihop": analysis.is_multihop, "is_followup": analysis.is_followup,
                          "query_type_guess": analysis.query_type_guess,
                          "injection_flags": analysis.injection_flags},
                timestamp=now_iso())
            if write_log:
                log_record({
                    "query_id": qid, "timestamp": result.timestamp,
                    "pipeline_version": pipeline_version, "pipeline_used": gate.pipeline_used,
                    "customer_mode": customer_mode,
                    "router_mode": route_info.get("mode"), "model_selected": model_used,
                    "router_reason": route_info.get("reason"),
                    "retriever_path": [f"{e.step}:{e.status}" for e in trace if e.stage == "retrieval"],
                    "fallback_stage": fallback,
                    "generation_path": [f"{e.step}:{e.status}" for e in trace if e.stage == "generation"],
                    "retrieved_chunk_ids": [c.chunk["chunk_id"] for c in gate.candidates],
                    "retrieval_scores": [round(c.score, 4) for c in gate.candidates],
                    "confidence_score": gate.confidence, "threshold": gate.threshold,
                    "answer_mode": mode, "escalated": escalated, "escalation_id": escalation_id,
                    "latency_ms": result.latency_ms,
                    "citations": [c["doc_id"] for c in citations],
                    "query": query, "history_turns": len(history or []),
                    "chaos": chaos.active(), "notes": notes,
                    "analysis": result.analysis,
                }, secret=api_key, path=self.log_path)
            return result

        # ---- stage 4: confidence gate refusal (no LLM call) ------------------------
        if not gate.passed:
            tid = open_ticket(gate.refusal_reason, "refused", "", [])
            text = ("I don't know. The documentation I can search does not support an answer to "
                    "this question, so I have escalated it to a support agent" + _ticket_clause(tid) + ".")
            return finish("refused", text, [], tid)

        # ---- stage 3 result: unresolved source conflict -----------------------------
        conflict = gate.conflict
        sorted_cands = sorted(gate.candidates, key=lambda c: -c.score)
        if conflict.unresolved:
            tied_ids = set(conflict.conflict_doc_ids)
            tied = [c for c in sorted_cands if c.chunk["doc_id"] in tied_ids]
            tied_items = build_context(tied, budget_tokens=gen_cfg["context_budget_tokens"],
                                       reserve_top1=gen_cfg["context_reserve_top1"])
            text = ("The sources disagree and I can't tell which one applies to you. " +
                    " ".join(f"[{it.sid}] {it.chunk['title']} (version {it.chunk['version']}, "
                             f"{it.chunk['published_date']}) says: \"{_first_fact(it.chunk['chunk_text'])}\""
                             for it in tied_items))
            cites = [_citation(it) for it in tied_items]
            tid = open_ticket("unresolved source conflict", "conflict", text, cites)
            return finish("conflict", text + " I have escalated this to a support agent" + _ticket_clause(tid) + ".",
                          cites, tid)

        # ---- stage 5: routing -------------------------------------------------------
        requested_pc = get_pipeline(self.cfg, pipeline_version)
        rerank_used = gate.pipeline_used == pipeline_version and requested_pc.rerank
        if gate.pipeline_used == "bm25_only":
            limit = None                                  # BM25 margins have no fixed scale
        elif rerank_used:
            limit = self.cfg["router"]["low_margin_rerank"]
        else:
            limit = self.cfg["router"]["low_margin_cosine"]
        route_dec = route(analysis, margin=gate.retrieval.margin if gate.retrieval else None,
                          low_margin_limit=limit,
                          manual_choice=MODEL_CHOICE_TO_KEY.get(model_choice, "auto"))
        trace.append(Event("router", route_dec.model_key, "ok", route_dec.reason, 0.0))

        # ---- stage 6: generation with fallback ---------------------------------------
        items = build_context(sorted_cands, budget_tokens=gen_cfg["context_budget_tokens"],
                              reserve_top1=gen_cfg["context_reserve_top1"])
        validation: Validation | None = None
        if not api_key:
            trace.append(Event("generation", "llm", "skipped", "no API key entered in the UI", 0.0))
        else:
            llm = self.llm_factory(api_key)
            primary = route_dec.model_key
            alternate = alternate_of(primary)

            def call(model_key: str, strict: bool = False) -> Validation:
                if chaos.fail_all_models or (model_key == primary and chaos.fail_primary_model):
                    raise SimulatedFailure(f"simulated error from {model_key}")
                if model_key == primary and chaos.slow_llm:
                    raise SimulatedTimeout(f"simulated timeout from {model_key}")
                messages = build_messages(analysis.query, history, items, strict=strict)
                raw = llm.chat(model_slug(self.cfg, model_key), messages,
                               temperature=gen_cfg["temperature"], max_tokens=gen_cfg["max_tokens"])
                try:
                    parsed = parse_answer(raw)
                except ValueError as exc:
                    # Malformed JSON is a citation-check failure: it gets the stricter regeneration.
                    return Validation(ok=False, errors=[f"malformed JSON: {exc}"])
                return validate_answer(parsed, items)

            steps = [(primary, lambda: call(primary), gen_cfg["timeout_s"]),
                     (alternate, lambda: call(alternate), gen_cfg["timeout_s"])]
            try:
                used_model, validation = run_with_fallback("generation", steps, trace)
                if not validation.ok:
                    trace.append(Event("validation", used_model, "failed",
                                       "; ".join(validation.errors)[:200], 0.0))
                    try:
                        validation = call(used_model, strict=True)
                        trace.append(Event("validation", used_model,
                                           "ok" if validation.ok else "failed",
                                           "stricter regeneration", 0.0))
                    except Exception as exc:  # noqa: BLE001 - any regeneration failure -> extractive
                        trace.append(Event("validation", used_model, "failed",
                                           f"regeneration failed: {type(exc).__name__}", 0.0))
                        validation = None
                if validation is not None and validation.ok:
                    model_used = model_slug(self.cfg, used_model)
                else:
                    validation = None
            except AllStepsFailed:
                validation = None

        if validation is not None and validation.ok:
            text = render_answer(validation.sentences)
            used_ids: list[str] = []
            for s in validation.sentences:
                for c in s["cites"]:
                    if c not in used_ids:
                        used_ids.append(c)
            by_id = {it.sid: it for it in items}
            return finish("llm", text, [_citation(by_id[c]) for c in used_ids], None)

        # ---- final fallback: extractive excerpt + escalation ------------------------
        draft = extractive_answer(query, items)
        if draft is None:
            tid = open_ticket("no extractive passage", "refused", "", [])
            return finish("refused", "I don't know. No usable passage was found, so I have escalated "
                          "this question to a support agent" + _ticket_clause(tid) + ".", [], tid)
        by_id = {it.sid: it for it in items}
        cited = by_id[draft["cites"][0]]
        cites = [_citation(cited)]
        text = (f"Showing documentation excerpt — AI summary unavailable: \"{draft['text']}\" "
                f"[{cited.sid}]")
        tid = open_ticket("generation unavailable", "extractive", text, cites)
        return finish("extractive", text + " I have also escalated this to a support agent" + _ticket_clause(tid) + ".",
                      cites, tid)


def _ticket_clause(tid: str | None) -> str:
    """' (ticket ESC-…)' when a ticket exists, nothing when tickets are not being written (eval runs)."""
    return "" if not tid or tid == "not-written" else f" (ticket {tid})"


def _citation(item) -> dict:
    c = item.chunk
    return {"sid": item.sid, "doc_id": c["doc_id"], "title": c["title"], "version": c["version"],
            "published_date": c["published_date"], "access_tier": c["access_tier"],
            "section_title": c["section_title"], "passage": item.text}


def _first_fact(text: str) -> str:
    import re
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    for s in sentences:
        if re.search(r"\d", s) and len(s) > 12:
            return re.sub(r"^\d+\.\s*", "", s)
    return sentences[0] if sentences else text[:200]


def build_assistant(config_path=None, **kwargs) -> Assistant:
    cfg = load_config(config_path) if config_path else load_config()
    return Assistant(cfg=cfg, **kwargs)
