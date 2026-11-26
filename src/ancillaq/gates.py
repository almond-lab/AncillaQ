"""Fast mathematical kill-switches & architectural gatekeepers (<10s) for quantum circuit optimization."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Callable, Sequence

import numpy as np

from .native import NATIVE_AVAILABLE, KmbTape, scan_kmb_conditions_fast

try:
    from scipy.optimize import linprog as _scipy_linprog
    SCIPY_LP_AVAILABLE = True
except ImportError:  # pragma: no cover
    _scipy_linprog = None
    SCIPY_LP_AVAILABLE = False


@dataclass
class PruningReport:
    """Summary of minimax LP rotation pruning, Clifford snapping, and T-gate snapping."""

    baseline_margin: float
    baseline_feasible: bool
    num_rotations: int
    droppable_indices: list[int]
    clifford_snappable: list[dict[str, object]]
    t_snappable: list[dict[str, object]]
    drop_margins: list[float]
    estimated_t_savings_upper: int
    elapsed_ms: float


class RotationPruningGate:
    """Exact minimax ``L_inf`` LP kill-switch for testing rotation drops, Clifford snaps, and T snaps.

    Given a linear phase design matrix ``A`` of shape ``(N, M)``, target phases ``y`` (in turns),
    and per-row error tolerances ``tol``, solves::

        min_{theta, t} t   s.t.   |A @ theta - y| <= t * tol

    via HiGHS simplex/IPM (`scipy.optimize.linprog`) to certify in seconds:
      1. Baseline feasibility (`t <= 1.0`),
      2. Every single rotation `j` that can be **dropped** (`theta_j = 0`) while staying feasible,
      3. Every rotation `j` that can be **snapped to Clifford** (`0, 1/4, 1/2, 3/4` turns),
      4. Every rotation `j` that can be **snapped to a T gate** (`k/8` turns).
    """

    def __init__(self, *, t_cost_per_rotation: int = 34):
        self.t_cost_per_rotation = int(t_cost_per_rotation)

    def _solve_minimax(
        self,
        A: np.ndarray,
        y: np.ndarray,
        tol: np.ndarray,
        *,
        fixed: dict[int, float] | None = None,
    ) -> tuple[float, np.ndarray | None]:
        if not SCIPY_LP_AVAILABLE:  # pragma: no cover
            raise RuntimeError("RotationPruningGate requires scipy>=1.13 (HiGHS linprog)")
        N, M = A.shape
        fixed = fixed or {}
        free_cols = [j for j in range(M) if j not in fixed]
        rhs_shift = np.zeros(N, dtype=np.float64)
        for j, val in fixed.items():
            rhs_shift += A[:, j] * float(val)
        y_eff = y - rhs_shift

        k = len(free_cols)
        # Variables: [theta_free (k), t (1)]
        c = np.zeros(k + 1, dtype=np.float64)
        c[-1] = 1.0

        A_free = A[:, free_cols] if k > 0 else np.zeros((N, 0), dtype=np.float64)
        # Constraints:
        #   A_free @ theta - t * tol <= y_eff
        #  -A_free @ theta - t * tol <= -y_eff
        col_t = -tol.reshape(N, 1)
        A_ub = np.vstack([
            np.hstack([A_free, col_t]),
            np.hstack([-A_free, col_t]),
        ])
        b_ub = np.concatenate([y_eff, -y_eff])
        bounds = [(None, None)] * k + [(0.0, None)]
        res = _scipy_linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success:
            return float("inf"), None
        theta_full = np.zeros(M, dtype=np.float64)
        for j, val in fixed.items():
            theta_full[j] = float(val)
        if k > 0:
            theta_full[free_cols] = res.x[:k]
        return float(res.x[-1]), theta_full

    def screen(
        self,
        A: np.ndarray,
        target_turns: np.ndarray,
        tolerances_turns: np.ndarray | float,
        *,
        check_clifford: bool = True,
        check_t_snap: bool = True,
    ) -> PruningReport:
        t0 = time.perf_counter()
        A_mat = np.asarray(A, dtype=np.float64)
        y = np.asarray(target_turns, dtype=np.float64).ravel()
        N, M = A_mat.shape
        if np.ndim(tolerances_turns) == 0:
            tol = np.full(N, float(tolerances_turns), dtype=np.float64)
        else:
            tol = np.asarray(tolerances_turns, dtype=np.float64).ravel()

        base_margin, base_theta = self._solve_minimax(A_mat, y, tol)
        base_ok = base_margin <= 1.0

        droppable: list[int] = []
        drop_margins: list[float] = []
        clifford_snaps: list[dict[str, object]] = []
        t_snaps: list[dict[str, object]] = []

        clifford_grid = (0.0, 0.25, 0.5, 0.75, -0.25)
        t_grid = (0.125, 0.375, 0.625, 0.875, -0.125, -0.375)

        for j in range(M):
            m_drop, _ = self._solve_minimax(A_mat, y, tol, fixed={j: 0.0})
            drop_margins.append(m_drop)
            if m_drop <= 1.0:
                droppable.append(j)
                continue

            snapped_cliff = False
            if check_clifford:
                # Test nearest Clifford candidates around base_theta[j]
                best_c = (float("inf"), 0.0)
                cands = list(clifford_grid)
                if base_theta is not None:
                    nearest = round(base_theta[j] * 4.0) / 4.0
                    cands = [nearest, nearest + 0.25, nearest - 0.25]
                for ang in dict.fromkeys(cands):
                    mc, _ = self._solve_minimax(A_mat, y, tol, fixed={j: ang})
                    if mc < best_c[0]:
                        best_c = (mc, ang)
                if best_c[0] <= 1.0:
                    clifford_snaps.append({"index": j, "angle_turns": best_c[1], "margin": best_c[0]})
                    snapped_cliff = True

            if check_t_snap and not snapped_cliff:
                best_t = (float("inf"), 0.125)
                cands = list(t_grid)
                if base_theta is not None:
                    nearest = (round(base_theta[j] * 4.0 - 0.5) + 0.5) / 4.0
                    cands = [nearest, nearest + 0.25, nearest - 0.25]
                for ang in dict.fromkeys(cands):
                    mt, _ = self._solve_minimax(A_mat, y, tol, fixed={j: ang})
                    if mt < best_t[0]:
                        best_t = (mt, ang)
                if best_t[0] <= 1.0:
                    t_snaps.append({"index": j, "angle_turns": best_t[1], "margin": best_t[0]})

        est_savings = (
            (len(droppable) + len(clifford_snaps)) * self.t_cost_per_rotation
            + len(t_snaps) * max(0, self.t_cost_per_rotation - 1)
        )
        return PruningReport(
            baseline_margin=base_margin,
            baseline_feasible=base_ok,
            num_rotations=M,
            droppable_indices=droppable,
            clifford_snappable=clifford_snaps,
            t_snappable=t_snaps,
            drop_margins=drop_margins,
            estimated_t_savings_upper=est_savings,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )


class ArithmeticTaperGate:
    """Mandatory structural check for arithmetic tapering proposals (forbids silent algebraic no-ops).

    Every tapering / rounding / bit-drop proposal MUST assert ``ndiff > 0`` on the evaluation grid
    so a broken flag or unhooked code path is never mistaken for a "zero-error compression win".
    """

    def verify(
        self,
        baseline_outputs: np.ndarray,
        candidate_outputs: np.ndarray,
        *,
        tolerance: float,
        require_nontrivial: bool = True,
    ) -> dict[str, object]:
        base = np.asarray(baseline_outputs, dtype=np.float64).ravel()
        cand = np.asarray(candidate_outputs, dtype=np.float64).ravel()
        if base.shape != cand.shape:
            raise ValueError("baseline_outputs and candidate_outputs must have identical shapes")
        diff = np.abs(cand - base)
        ndiff = int(np.count_nonzero(diff > 0.0))
        is_noop = ndiff == 0
        if require_nontrivial and is_noop:
            raise AssertionError(
                "ArithmeticTaperGate FAILED: ndiff == 0 (algebraic no-op detected; "
                "the candidate produced bit-identical outputs to baseline)"
            )
        max_err = float(np.max(diff)) if diff.size else 0.0
        rms_err = float(np.sqrt(np.mean(diff * diff))) if diff.size else 0.0
        passed = (not is_noop) and (max_err <= float(tolerance))
        return {
            "num_samples": int(base.size),
            "ndiff": ndiff,
            "is_noop": is_noop,
            "max_abs_error": max_err,
            "rms_error": rms_err,
            "tolerance": float(tolerance),
            "margin_ratio": max_err / max(1e-15, float(tolerance)),
            "passed": passed,
        }


class ConditionBitTracer:
    """Streaming condition-bit provenance classifier (OR-accumulator vs XOR-parity vs direct-HMR).

    Uses AncillaQ's zero-copy C++20 ``scan_kmb_conditions_fast`` kernel to scan 70M+ op `.kmb` files
    in under a second, annotating every `PUSH_CONDITION` block with:
      - Classical bit kind (`or_accumulator`, `xor_parity`, `direct_hmr`, `mixed_classical`),
      - Exact analytical activation probability estimate (`1 - 2^{-k}` for `k`-write OR vs `0.5` for XOR),
      - Expected executed Toffoli weight (`pr_active * toffoli_count`),
      - Dynamic wire-permutation hazard flag (`conditional_cx_ops + conditional_swap_ops > 0`).
    """

    def trace(self, circuit: KmbTape | str | Path, *, top_blocks: int = 32) -> dict[str, object]:
        if NATIVE_AVAILABLE:
            raw = scan_kmb_conditions_fast(circuit, top_blocks=top_blocks)
        else:  # pragma: no cover
            raise RuntimeError("ConditionBitTracer requires the compiled ancillaq._native extension")

        def annotate(blocks: list[dict]) -> list[dict]:
            out = []
            for blk in blocks:
                item = dict(blk)
                kind = item["kind"]
                if kind == "or_accumulator":
                    k = max(1, int(item["bst1_writes"]))
                    pr_zero = 2.0 ** (-k)
                    pr_active = 1.0 - pr_zero
                elif kind in ("xor_parity", "direct_hmr"):
                    pr_zero = 0.5
                    pr_active = 0.5
                else:
                    pr_zero = 0.5
                    pr_active = 0.5
                item["est_pr_zero"] = pr_zero
                item["est_pr_active"] = pr_active
                item["est_expected_toffolis"] = pr_active * float(item["toffoli_count"])
                item["has_dynamic_wire_perm"] = (int(item["cond_cx_count"]) + int(item["cond_swap_count"])) > 0
                out.append(item)
            return out

        raw["top_blocks"] = annotate(raw["top_blocks"])
        raw["immediate_hmr_top_blocks"] = annotate(raw["immediate_hmr_top_blocks"])
        raw["has_global_dynamic_wire_perm"] = (
            int(raw["conditional_cx_ops"]) + int(raw["conditional_swap_ops"]) > 0
        )
        return raw


class BijectiveTransformGatekeeper:
    """Evaluates whether a bijective / reversible transform beats Horner/in-place baseline on score."""

    def __init__(self, score_fn: Callable[[float, float], float] | None = None):
        self.score_fn = score_fn if score_fn is not None else (lambda q, t: float(q) * float(t))

    def evaluate(
        self,
        *,
        base_qubits: int,
        base_toffolis: float,
        delta_qubits: int,
        delta_toffolis_forward: float,
        uncompute_multiplier: float = 2.0,
        qubit_cap: int | None = None,
    ) -> dict[str, object]:
        """Price a candidate bijective transform including uncomputation and width-price penalty."""
        new_q = int(base_qubits) + int(delta_qubits)
        delta_t_total = float(delta_toffolis_forward) * float(uncompute_multiplier)
        new_t = float(base_toffolis) + delta_t_total
        base_score = float(self.score_fn(base_qubits, base_toffolis))
        new_score = float(self.score_fn(new_q, new_t))
        cap_violation = (qubit_cap is not None) and (new_q > int(qubit_cap))

        # Finite-difference width price: how many Toffolis 1 qubit costs around baseline
        dq_score = float(self.score_fn(base_qubits + 1, base_toffolis)) - base_score
        dt_score = max(1e-12, float(self.score_fn(base_qubits, base_toffolis + 1.0)) - base_score)
        toffolis_per_qubit = dq_score / dt_score
        breakeven_t_reduction = max(0.0, float(delta_qubits) * toffolis_per_qubit)

        verdict = "NO_GO" if (cap_violation or new_score >= base_score) else "GO"
        return {
            "verdict": verdict,
            "cap_violation": cap_violation,
            "base_qubits": int(base_qubits),
            "new_qubits": new_q,
            "base_toffolis": float(base_toffolis),
            "new_toffolis": new_t,
            "base_score": base_score,
            "new_score": new_score,
            "score_ratio": new_score / max(1e-15, base_score),
            "toffolis_per_qubit_price": toffolis_per_qubit,
            "breakeven_toffoli_savings": breakeven_t_reduction,
        }


class BatchSizeOptimizer:
    """Exact ``(J, lb)`` space-time curve optimizer modeling divisibility zero-pad penalties and qubit caps."""

    def __init__(self, score_fn: Callable[[int, float], float] | None = None):
        self.score_fn = score_fn if score_fn is not None else (lambda q, t: float(q) * float(t))

    def sweep(
        self,
        *,
        total_items: int,
        base_qubits: int,
        bit_width: int,
        j_values: Sequence[int],
        lb_values: Sequence[int] = (0, 1, 2, 3, 4, 5),
        qubit_cap: int | None = None,
        per_item_compute_toffolis: float = 0.0,
        unload_overhead_per_pad_slot: float = 2.0,
        extra_qubits_per_j: int = 0,
    ) -> dict[str, object]:
        """Evaluate every ``(J, lb)`` pair, accounting for zero-padding when ``total_items % J != 0``."""
        N = int(total_items)
        B = int(bit_width)
        rows: list[dict[str, object]] = []

        for J in j_values:
            J_int = int(J)
            if J_int < 1:
                continue
            num_batches = math.ceil(N / J_int)
            padded_items = num_batches * J_int
            pad_slots = padded_items - N
            n_batch_addr = max(1, (num_batches - 1).bit_length())

            for lb in lb_values:
                lb_int = int(lb)
                K = 1 << lb_int
                if K > max(1, num_batches * 2):
                    continue
                q_unary = max(0, n_batch_addr - lb_int - 1)
                q_copy = (K - 1) * B
                q_total = int(base_qubits) + int(extra_qubits_per_j) * J_int + q_unary + q_copy
                if qubit_cap is not None and q_total > int(qubit_cap):
                    continue

                # Batched QROAM lookup + MBU cleanup + zero-pad unload penalty
                blocks = math.ceil(num_batches / K)
                load_tof = max(0, blocks - 1) + (K - 1) * B
                lb_u = max(0, min(n_batch_addr, int(round(0.5 * math.log2(max(1, num_batches))))))
                Ku = 1 << lb_u
                cleanup_tof = (max(0, math.ceil(num_batches / Ku) - 1) + Ku) if lb_int > 0 else 0
                pad_penalty = float(pad_slots) * float(unload_overhead_per_pad_slot)
                total_tof = float(J_int) * float(load_tof + cleanup_tof) + float(N) * float(per_item_compute_toffolis) + pad_penalty
                score = float(self.score_fn(q_total, total_tof))
                rows.append({
                    "J": J_int,
                    "lb": lb_int,
                    "num_batches": num_batches,
                    "pad_slots": pad_slots,
                    "divisible": pad_slots == 0,
                    "qubits": q_total,
                    "qubit_headroom": (int(qubit_cap) - q_total) if qubit_cap is not None else None,
                    "toffolis": total_tof,
                    "pad_penalty_toffolis": pad_penalty,
                    "score": score,
                })

        rows.sort(key=lambda r: (r["score"], r["toffolis"], r["qubits"]))
        return {
            "total_items": N,
            "bit_width": B,
            "qubit_cap": qubit_cap,
            "best": rows[0] if rows else None,
            "candidates": rows,
        }
