"""Fallback chain and failure injection.

Real failures and simulated failures take the same code path: a step raises, or it
times out, and the chain moves to the next step. Every attempt is recorded in a trace.

Principle: degrade to a less capable but still grounded answer, never to an ungrounded one.
"""
from __future__ import annotations

import concurrent.futures as cf
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable


@dataclass
class ChaosFlags:
    """UI "Chaos" switches. All default to off."""
    fail_retriever: bool = False      # v2 hybrid/rerank path fails (-> v1)
    fail_dense: bool = False          # dense index unavailable (-> BM25-only)
    slow_llm: bool = False            # primary model times out (-> alternate model)
    fail_primary_model: bool = False  # primary model returns an error (-> alternate model)
    fail_all_models: bool = False     # both models fail (-> extractive answer)

    def any(self) -> bool:
        return any(asdict(self).values())

    def active(self) -> list[str]:
        return [k for k, v in asdict(self).items() if v]


class SimulatedFailure(RuntimeError):
    pass


class SimulatedTimeout(TimeoutError):
    pass


class AllStepsFailed(RuntimeError):
    def __init__(self, stage: str):
        super().__init__(f"all steps failed in stage '{stage}'")
        self.stage = stage


@dataclass
class Event:
    stage: str
    step: str
    status: str        # ok | failed | timeout
    detail: str
    ms: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_with_timeout(fn: Callable[[], Any], timeout_s: float) -> Any:
    pool = cf.ThreadPoolExecutor(max_workers=1)
    fut = pool.submit(fn)
    try:
        return fut.result(timeout=timeout_s)
    except cf.TimeoutError as exc:
        if fut.done():  # the step itself raised a TimeoutError (e.g. a simulated one): keep it
            raise
        raise TimeoutError(f"exceeded {timeout_s:.1f}s") from exc
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def run_with_fallback(stage: str, steps: list[tuple[str, Callable[[], Any], float]],
                      trace: list[Event]) -> tuple[str, Any]:
    """Try each (name, fn, timeout_s) in order. Return (name_used, result) on the first success."""
    for name, fn, timeout_s in steps:
        t0 = time.perf_counter()
        try:
            result = run_with_timeout(fn, timeout_s)
        except TimeoutError as exc:
            trace.append(Event(stage, name, "timeout", str(exc) or "timed out",
                               (time.perf_counter() - t0) * 1000))
            continue
        except Exception as exc:  # noqa: BLE001 - any step failure moves the chain on
            trace.append(Event(stage, name, "failed", f"{type(exc).__name__}: {exc}"[:200],
                               (time.perf_counter() - t0) * 1000))
            continue
        trace.append(Event(stage, name, "ok", "", (time.perf_counter() - t0) * 1000))
        return name, result
    raise AllStepsFailed(stage)
