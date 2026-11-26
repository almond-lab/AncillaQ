"""Disciplined research governance: CostLedger, ExpensiveHMRProfiler, SprintRunner, and Linux fork-safe parallelism."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, asdict
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Callable, Iterator

from .gates import ConditionBitTracer
from .native import KmbTape


@dataclass
class CostFamily:
    """One cost-attributed circuit component."""

    name: str
    forward_toffolis: float
    reverse_toffolis: float = 0.0
    static_toffolis: float | None = None
    mean_executed_toffolis: float | None = None
    extra_qubits: int = 0

    @property
    def total_toffolis(self) -> float:
        if self.mean_executed_toffolis is not None:
            return float(self.mean_executed_toffolis)
        return float(self.forward_toffolis) + float(self.reverse_toffolis)


class CostLedger:
    """Explicit cost attribution ledger pricing Toffoli families, width (``dScore/dQ``), and failure-budget penalties."""

    def __init__(
        self,
        *,
        total_qubits: int,
        failure_prob: float = 0.0,
        score_fn: Callable[[float, float], float] | None = None,
    ):
        self.total_qubits = int(total_qubits)
        self.failure_prob = float(failure_prob)
        if not (0.0 <= self.failure_prob < 1.0):
            raise ValueError("failure_prob must be in [0, 1)")
        self.score_fn = score_fn if score_fn is not None else (lambda q, t: float(q) * float(t))
        self.families: list[CostFamily] = []

    def add_family(
        self,
        name: str,
        *,
        forward_toffolis: float,
        reverse_toffolis: float = 0.0,
        static_toffolis: float | None = None,
        mean_executed_toffolis: float | None = None,
        extra_qubits: int = 0,
    ) -> "CostLedger":
        self.families.append(
            CostFamily(
                name=name,
                forward_toffolis=float(forward_toffolis),
                reverse_toffolis=float(reverse_toffolis),
                static_toffolis=static_toffolis,
                mean_executed_toffolis=mean_executed_toffolis,
                extra_qubits=int(extra_qubits),
            )
        )
        return self

    def summary(self) -> dict[str, object]:
        total_mean_t = sum(f.total_toffolis for f in self.families)
        total_static_t = sum(
            float(f.static_toffolis if f.static_toffolis is not None else f.total_toffolis)
            for f in self.families
        )
        total_fwd = sum(f.forward_toffolis for f in self.families)
        total_rev = sum(f.reverse_toffolis for f in self.families)
        fail_mult = 1.0 / (1.0 - self.failure_prob)
        effective_t = total_mean_t * fail_mult
        base_score = float(self.score_fn(self.total_qubits, effective_t))

        # Exact finite-difference width price & 1% failure price in Toffoli equivalents
        dq = float(self.score_fn(self.total_qubits + 1, effective_t)) - base_score
        dt = max(1e-12, float(self.score_fn(self.total_qubits, effective_t + 1.0)) - base_score)
        toffolis_per_qubit = dq / dt
        p_plus = min(0.999, self.failure_prob + 0.01)
        dfail = float(self.score_fn(self.total_qubits, total_mean_t / (1.0 - p_plus))) - base_score
        toffolis_per_1pct_failure = dfail / dt

        breakdown = []
        for f in sorted(self.families, key=lambda x: x.total_toffolis, reverse=True):
            share = f.total_toffolis / max(1e-12, total_mean_t)
            breakdown.append({
                "name": f.name,
                "forward_toffolis": f.forward_toffolis,
                "reverse_toffolis": f.reverse_toffolis,
                "total_toffolis": f.total_toffolis,
                "share": share,
                "extra_qubits": f.extra_qubits,
            })

        return {
            "total_qubits": self.total_qubits,
            "total_mean_toffolis": total_mean_t,
            "total_static_toffolis": total_static_t,
            "forward_toffolis": total_fwd,
            "reverse_toffolis": total_rev,
            "reverse_share": total_rev / max(1e-12, total_fwd + total_rev),
            "failure_prob": self.failure_prob,
            "failure_multiplier": fail_mult,
            "effective_toffolis": effective_t,
            "score": base_score,
            "toffolis_per_qubit": toffolis_per_qubit,
            "toffolis_per_1pct_failure": toffolis_per_1pct_failure,
            "families": breakdown,
        }


class ExpensiveHMRProfiler:
    """Identifies and ranks immediate-``HMR``-triggered ``PUSH_CONDITION`` repair blocks."""

    def __init__(self) -> None:
        self._tracer = ConditionBitTracer()

    def profile(self, circuit: KmbTape | str | Path, *, top_k: int = 16) -> dict[str, object]:
        trace = self._tracer.trace(circuit, top_blocks=top_k)
        hmr_blocks = trace["immediate_hmr_top_blocks"]
        total_hmr_static = sum(int(b["toffoli_count"]) for b in hmr_blocks)
        total_hmr_expected = sum(float(b["est_expected_toffolis"]) for b in hmr_blocks)
        return {
            "total_ops": trace["total_ops"],
            "static_toffoli": trace["static_toffoli"],
            "immediate_hmr_blocks_total": trace["immediate_hmr_blocks"],
            "top_immediate_hmr_blocks": hmr_blocks,
            "top_k_static_toffolis": total_hmr_static,
            "top_k_expected_toffolis": total_hmr_expected,
            "elapsed_ms": trace["elapsed_ms"],
        }


@dataclass
class SprintDecision:
    """Timeboxed research sprint gate decision."""

    sprint_name: str
    action: str  # "CONTINUE" | "PARK" | "PROMOTE" | "ABORT_SLOW_ITER"
    elapsed_min: float
    best_score_boost: float
    estimated_prob: float
    reason: str


class SprintRunner:
    """Timeboxed research sprint governor (30-min gate / >=70% continuation prob / 60-min hard cap + BLAS guardrail)."""

    def __init__(
        self,
        name: str,
        *,
        budget_min: float = 30.0,
        continue_prob: float = 0.70,
        hard_cap_min: float = 60.0,
        min_score_boost: float = 0.05,
        max_iter_seconds: float = 10.0,
    ):
        self.name = name
        self.budget_min = float(budget_min)
        self.continue_prob = float(continue_prob)
        self.hard_cap_min = float(hard_cap_min)
        self.min_score_boost = float(min_score_boost)
        self.max_iter_seconds = float(max_iter_seconds)
        self._start_t = time.monotonic()
        self.events: list[dict[str, object]] = []

    @property
    def elapsed_min(self) -> float:
        return (time.monotonic() - self._start_t) / 60.0

    def check_iteration_speed(self, iter_seconds: float, *, label: str = "inner_step") -> SprintDecision | None:
        """BLAS / unvectorized-loop guardrail: immediately flag abnormally slow single iterations."""
        self.events.append({"kind": "iter_speed", "label": label, "iter_seconds": float(iter_seconds)})
        if float(iter_seconds) > self.max_iter_seconds:
            return SprintDecision(
                sprint_name=self.name,
                action="ABORT_SLOW_ITER",
                elapsed_min=self.elapsed_min,
                best_score_boost=0.0,
                estimated_prob=0.0,
                reason=(
                    f"Iteration '{label}' took {iter_seconds:.2f}s > guardrail {self.max_iter_seconds:.2f}s; "
                    "check BLAS threading / vectorization / C++20 kernel before continuing"
                ),
            )
        return None

    def evaluate_gate(
        self,
        *,
        best_score_boost: float,
        estimated_prob: float,
        elapsed_min_override: float | None = None,
    ) -> SprintDecision:
        """Apply the 30-min / 70%-probability / 60-min hard-cap sprint decision rule."""
        elapsed = self.elapsed_min if elapsed_min_override is None else float(elapsed_min_override)
        boost = float(best_score_boost)
        prob = float(estimated_prob)

        if boost >= self.min_score_boost:
            decision = SprintDecision(
                sprint_name=self.name,
                action="PROMOTE",
                elapsed_min=elapsed,
                best_score_boost=boost,
                estimated_prob=prob,
                reason=f"Achieved score boost {boost:+.4f} >= threshold {self.min_score_boost:+.4f}",
            )
        elif elapsed >= self.hard_cap_min:
            decision = SprintDecision(
                sprint_name=self.name,
                action="PARK",
                elapsed_min=elapsed,
                best_score_boost=boost,
                estimated_prob=prob,
                reason=f"Reached hard cap ({elapsed:.1f}m >= {self.hard_cap_min:.1f}m) without target boost",
            )
        elif elapsed >= self.budget_min:
            if prob >= self.continue_prob:
                decision = SprintDecision(
                    sprint_name=self.name,
                    action="CONTINUE",
                    elapsed_min=elapsed,
                    best_score_boost=boost,
                    estimated_prob=prob,
                    reason=f"30-min gate passed: P={prob:.0%} >= {self.continue_prob:.0%}; extending up to {self.hard_cap_min:.0f}m",
                )
            else:
                decision = SprintDecision(
                    sprint_name=self.name,
                    action="PARK",
                    elapsed_min=elapsed,
                    best_score_boost=boost,
                    estimated_prob=prob,
                    reason=f"30-min gate parked: P={prob:.0%} < {self.continue_prob:.0%}",
                )
        else:
            decision = SprintDecision(
                sprint_name=self.name,
                action="CONTINUE",
                elapsed_min=elapsed,
                best_score_boost=boost,
                estimated_prob=prob,
                reason=f"Within initial {self.budget_min:.0f}m budget ({elapsed:.1f}m elapsed)",
            )
        self.events.append({"kind": "gate", **asdict(decision)})
        return decision

    def write_log(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"sprint": self.name, "events": self.events}, indent=2))
        return p


def _worker_init_single_thread() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"


@contextmanager
def fork_pool(processes: int | None = None) -> Iterator[mp.pool.Pool]:
    """Linux ``fork``-safe worker pool (avoids Python 3.14 ``forkserver`` stalls and BLAS oversubscription)."""
    method = "fork" if sys.platform.startswith("linux") else "spawn"
    ctx = mp.get_context(method)
    pool = ctx.Pool(processes=processes, initializer=_worker_init_single_thread)
    try:
        yield pool
    finally:
        pool.close()
        pool.join()
