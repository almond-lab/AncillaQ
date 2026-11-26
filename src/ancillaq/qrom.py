"""QROM table forensics, selective chain unlocking, auto-split QROM dispatch, matroid-parity planning, and B23 annealing."""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Sequence

import numpy as np

from .native import NATIVE_AVAILABLE, b23_plane_anneal_fast, gf2_rank_fast
from .tensors import _anf_mobius_2d, lovasz_matroid_parity_rank, search_relation_hyperplanes


def _gf2_nullspace_rows(mat: np.ndarray) -> np.ndarray:
    A = (np.asarray(mat, dtype=np.uint8) & 1).copy()
    m, n = A.shape
    pivots: list[int] = []
    row = 0
    for col in range(n):
        if row >= m:
            break
        piv = -1
        for r in range(row, m):
            if A[r, col]:
                piv = r
                break
        if piv < 0:
            continue
        if piv != row:
            A[[row, piv]] = A[[piv, row]]
        for r in range(m):
            if r != row and A[r, col]:
                A[r] ^= A[row]
        pivots.append(col)
        row += 1
    piv_set = set(pivots)
    free_cols = [c for c in range(n) if c not in piv_set]
    basis = np.zeros((len(free_cols), n), dtype=np.uint8)
    for k, fc in enumerate(free_cols):
        basis[k, fc] = 1
        for r, pc in enumerate(pivots):
            if A[r, fc]:
                basis[k, pc] = 1
    return basis


def _gf2_inv(mat: np.ndarray) -> np.ndarray:
    """Invert a square binary matrix over GF(2)."""
    A = (np.asarray(mat, dtype=np.uint8) & 1).copy()
    n = A.shape[0]
    aug = np.hstack([A, np.eye(n, dtype=np.uint8)])
    for col in range(n):
        piv = -1
        for r in range(col, n):
            if aug[r, col]:
                piv = r
                break
        if piv < 0:
            raise ValueError("Matrix is singular over GF(2)")
        if piv != col:
            aug[[col, piv]] = aug[[piv, col]]
        for r in range(n):
            if r != col and aug[r, col]:
                aug[r] ^= aug[col]
    return aug[:, n:]


@dataclass
class TableTensor:
    """Structured representation of a Boolean lookup table ``T[batch, addr] -> bit_width-bit word``."""

    words: np.ndarray  # shape (num_batches, N) uint64
    bit_width: int
    n_addr: int

    @classmethod
    def from_array(cls, arr: np.ndarray | Sequence[int], *, bit_width: int | None = None) -> "TableTensor":
        a = np.asarray(arr, dtype=np.uint64)
        if a.ndim == 1:
            a = a[None, :]
        elif a.ndim != 2:
            raise ValueError("TableTensor expects a 1D (N,) or 2D (B_batches, N) integer array")
        N = a.shape[1]
        n_addr = max(1, (N - 1).bit_length())
        if (1 << n_addr) != N:
            # Zero-pad to next power of 2
            padded = np.zeros((a.shape[0], 1 << n_addr), dtype=np.uint64)
            padded[:, :N] = a
            a = padded
        if bit_width is None:
            mx = int(np.max(a)) if a.size else 1
            bit_width = max(1, mx.bit_length())
        return cls(words=a, bit_width=int(bit_width), n_addr=int(n_addr))


def inspect_table(
    table: TableTensor | np.ndarray | Sequence[int],
    *,
    bit_width: int | None = None,
) -> dict[str, object]:
    """Forensic QROM table profiler: dead words, pair-XOR parities, nonlinear ANF rank, parity basis ``H_k``, and curvature share."""
    t0 = time.perf_counter()
    tt = table if isinstance(table, TableTensor) else TableTensor.from_array(table, bit_width=bit_width)
    B = tt.bit_width
    N = 1 << tt.n_addr
    shifts = np.arange(B, dtype=np.uint64)[None, :]
    deg = np.array([idx.bit_count() for idx in range(N)], dtype=np.int32)
    nl_rows = deg >= 2

    batches_info: list[dict[str, object]] = []
    total_nl_monomials = 0
    for b_idx in range(tt.words.shape[0]):
        w = tt.words[b_idx]
        dead_words = int(np.count_nonzero(w == 0))
        bits = ((w[:, None] >> shifts) & np.uint64(1)).astype(np.uint8)
        anf = _anf_mobius_2d(bits)
        nl_anf = anf[nl_rows]  # (M_nl, B)
        rk_nonsep = int(gf2_rank_fast(nl_anf)) if (NATIVE_AVAILABLE and nl_anf.size) else int(
            B - _gf2_nullspace_rows(nl_anf).shape[0]
        )
        H_k = _gf2_nullspace_rows(nl_anf)
        per_bit_nl = np.sum(nl_anf, axis=0).astype(int)
        nl_sum = int(np.sum(per_bit_nl))
        total_nl_monomials += nl_sum

        # Check adjacent bit-pair parities (e.g. b5^b6) for zero/constant/low-weight patterns
        adj_parities = []
        for c in range(B - 1):
            xor_col = bits[:, c] ^ bits[:, c + 1]
            ones = int(np.sum(xor_col))
            if ones == 0 or ones == N:
                adj_parities.append({"pair": [c, c + 1], "constant_xor": int(ones == N)})

        batches_info.append({
            "batch": b_idx,
            "dead_words": dead_words,
            "dead_fraction": dead_words / float(N),
            "rk_nonsep": rk_nonsep,
            "free_affine_parity_bits": int(H_k.shape[0]),
            "parity_basis_H": H_k.tolist(),
            "per_bit_nonlinear_weight": per_bit_nl.tolist(),
            "total_nonlinear_weight": nl_sum,
            "constant_adjacent_parities": adj_parities,
        })

    for info in batches_info:
        info["curvature_share"] = (
            float(info["total_nonlinear_weight"]) / float(max(1, total_nl_monomials))
        )

    return {
        "num_batches": int(tt.words.shape[0]),
        "num_entries": N,
        "n_addr": tt.n_addr,
        "bit_width": B,
        "total_nonlinear_weight": total_nl_monomials,
        "batches": batches_info,
        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
    }


class SelectiveChainUnlocker:
    """Curvature-weighted ``b0``-chain / tree-level unlocker via exact 0/1 knapsack under an extra-cost budget.

    Instead of unlocking an entire Givens/rotation tree uniformly, ranks each locked level ``k`` by
    its exact curvature share ``c_k`` vs its unlock Toffoli cost ``cost_k``, returning the optimal
    subset that captures maximum curvature within ``budget_toffolis``.
    """

    def select(
        self,
        curvatures: Sequence[float],
        unlock_costs: Sequence[int],
        *,
        budget_toffolis: int,
    ) -> dict[str, object]:
        curv = [float(c) for c in curvatures]
        costs = [int(w) for w in unlock_costs]
        if len(curv) != len(costs):
            raise ValueError("curvatures and unlock_costs must have identical lengths")
        n = len(curv)
        B = max(0, int(budget_toffolis))
        total_curv = sum(max(0.0, c) for c in curv)

        # Exact 0/1 knapsack DP
        dp = [0.0] * (B + 1)
        keep = [[False] * (B + 1) for _ in range(n)]
        for i in range(n):
            ci = max(0.0, curv[i])
            wi = max(0, costs[i])
            if wi > B:
                continue
            for cap in range(B, wi - 1, -1):
                cand = dp[cap - wi] + ci
                if cand > dp[cap] + 1e-15:
                    dp[cap] = cand
                    keep[i][cap] = True

        chosen: list[int] = []
        cap = B
        for i in range(n - 1, -1, -1):
            if keep[i][cap]:
                chosen.append(i)
                cap -= max(0, costs[i])
        chosen.reverse()
        used_cost = sum(costs[i] for i in chosen)
        captured = sum(curv[i] for i in chosen)
        return {
            "unlocked_levels": chosen,
            "used_toffolis": used_cost,
            "budget_toffolis": B,
            "captured_curvature": captured,
            "captured_share": captured / max(1e-15, total_curv),
            "per_level_efficiency": [
                {"level": i, "curvature": curv[i], "cost": costs[i], "curv_per_toffoli": curv[i] / max(1, costs[i])}
                for i in range(n)
            ],
        }


class AutoSplitDispatcher:
    """Automatic dispatcher between ``lb=3`` sliding-cache QROM, ``lb=4`` ``A4B4`` split QROM, and planted-rank QROAM."""

    def dispatch(
        self,
        *,
        num_entries: int,
        bit_width: int,
        base_qubits: int,
        qubit_cap: int | None = None,
        planted_fraction: float = 0.0,
        num_groups_g: int = 1,
        passes_p: int = 1,
    ) -> dict[str, object]:
        N = max(2, int(num_entries))
        B = max(1, int(bit_width))
        m = (N - 1).bit_length()
        # Planted rank-1/2 yield formula: P * 2^(m - 2g) * f_plant
        planted_yield = float(passes_p) * float(2 ** max(0, m - 2 * int(num_groups_g))) * float(planted_fraction)

        strategies = []
        for name, lb, split_factor in (
            ("sliding_cache_lb3", 3, 1),
            ("a4b4_split_lb4", 4, 2),
            ("compact_lb2", 2, 1),
            ("wide_lb5", 5, 2),
        ):
            if lb > m:
                continue
            K = 1 << lb
            bp = math.ceil(B / split_factor)
            q_extra = max(0, m - lb - 1) + (K - 1) * bp
            q_total = int(base_qubits) + q_extra
            if qubit_cap is not None and q_total > int(qubit_cap):
                continue
            blocks = math.ceil(N / K)
            load_tof = split_factor * (max(0, blocks - 1) + (K - 1) * bp)
            lb_u = max(0, min(m, int(round(0.5 * m))))
            Ku = 1 << lb_u
            cleanup_tof = split_factor * (max(0, math.ceil(N / Ku) - 1) + Ku)
            net_tof = max(1.0, float(load_tof + cleanup_tof) - planted_yield)
            strategies.append({
                "strategy": name,
                "lb": lb,
                "split_factor": split_factor,
                "qubits": q_total,
                "raw_toffolis": int(load_tof + cleanup_tof),
                "planted_savings": planted_yield,
                "net_toffolis": net_tof,
                "score_qt": q_total * net_tof,
            })

        strategies.sort(key=lambda s: (s["score_qt"], s["net_toffolis"]))
        return {
            "recommended": strategies[0] if strategies else None,
            "planted_yield_estimate": planted_yield,
            "strategies": strategies,
        }


class LinearMatroidParityPlanner:
    """Combines affine relation extraction + Lovasz ``GF(2^64)`` matroid parity into an explicit QROM synthesis plan."""

    def plan(self, table_words: Sequence[int] | np.ndarray, bit_width: int) -> dict[str, object]:
        t0 = time.perf_counter()
        words = np.asarray(table_words, dtype=np.uint64).ravel()
        N = words.size
        n_addr = (N - 1).bit_length()
        if N == 0 or (1 << n_addr) != N:
            raise ValueError("table_words length must be a power of two")
        B = int(bit_width)
        shifts = np.arange(B, dtype=np.uint64)[None, :]
        bits = ((words[:, None] >> shifts) & np.uint64(1)).astype(np.uint8)
        anf = _anf_mobius_2d(bits)
        deg = np.array([idx.bit_count() for idx in range(N)], dtype=np.int32)

        nl_anf = anf[deg >= 2]
        H_affine = _gf2_nullspace_rows(nl_anf)
        # Pick pivot columns to eliminate via free CX parity reconstructions
        eliminated_affine: list[int] = []
        used_pivots: set[int] = set()
        for row in H_affine:
            ones = [c for c in range(B) if row[c] and c not in used_pivots]
            if ones:
                piv = ones[-1]
                used_pivots.add(piv)
                eliminated_affine.append(piv)

        # Check remaining columns: separate purely quadratic (deg <= 2) vs higher degree (>= 3)
        remaining = [c for c in range(B) if c not in used_pivots]
        quad_cols: list[int] = []
        higher_cols: list[int] = []
        quad_rows = np.flatnonzero(deg == 2)
        high_rows = np.flatnonzero(deg >= 3)
        quad_slices = []
        for c in remaining:
            if not np.any(anf[high_rows, c]):
                quad_cols.append(c)
                S = np.zeros((n_addr, n_addr), dtype=np.uint8)
                for r_idx in quad_rows:
                    if anf[r_idx, c]:
                        lo = (int(r_idx) & -int(r_idx)).bit_length() - 1
                        hi = (int(r_idx) ^ (1 << lo)).bit_length() - 1
                        S[lo, hi] = 1
                quad_slices.append(S)
            else:
                higher_cols.append(c)

        quad_lovasz = (
            lovasz_matroid_parity_rank(np.stack(quad_slices, axis=0))
            if quad_slices and NATIVE_AVAILABLE
            else {"min_pair_ands": 0}
        )
        rel_scan = search_relation_hyperplanes(words, B)
        return {
            "bit_width": B,
            "n_addr": n_addr,
            "free_affine_eliminated_bits": sorted(eliminated_affine),
            "quadratic_only_bits": quad_cols,
            "quadratic_lovasz_and_bound": int(quad_lovasz["min_pair_ands"]),
            "qroam_remaining_bits": higher_cols,
            "effective_qroam_width": len(higher_cols),
            "width_reduction_bits": B - len(higher_cols),
            "affine_parity_basis": H_affine.tolist(),
            "relation_hyperplanes": rel_scan["relations"][:16],
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }


class B23PlaneAnnealer:
    """High-level wrapper over C++20 ``b23_plane_anneal_fast`` with exact ``GF(2)`` inverse verification."""

    def anneal(
        self,
        table_words: Sequence[int] | np.ndarray,
        *,
        bit_width: int,
        steps: int = 50000,
        restarts: int = 4,
        temp_start: float = 2.0,
        temp_end: float = 0.05,
        seed: int = 42,
    ) -> dict[str, object]:
        words = np.asarray(table_words, dtype=np.uint64).ravel()
        N = words.size
        n_addr = (N - 1).bit_length()
        if N == 0 or (1 << n_addr) != N:
            raise ValueError("table_words length must be a power of two")
        B = int(bit_width)
        res = b23_plane_anneal_fast(
            words, n_addr, B,
            steps=steps, restarts=restarts,
            temp_start=temp_start, temp_end=temp_end, seed=seed,
        )
        rows_u64 = res["transform_rows"]
        L = np.zeros((B, B), dtype=np.uint8)
        for i in range(B):
            m = int(rows_u64[i])
            for j in range(B):
                if (m >> j) & 1:
                    L[i, j] = 1
        L_inv = _gf2_inv(L)
        assert np.array_equal((L_inv @ L) & 1, np.eye(B, dtype=np.uint8))
        # Estimate CX reconstruction gate count from off-diagonal 1s in L_inv
        cx_est = int(np.sum(L_inv)) - B
        return {
            "initial_nonlinear_weight": int(res["initial_score"]),
            "best_nonlinear_weight": int(res["best_score"]),
            "reduction": int(res["initial_score"] - res["best_score"]),
            "transform_L": L,
            "inverse_L": L_inv,
            "estimated_cx_reconstruction": max(0, cx_est),
            "per_bit_nonlinear_counts": res["per_bit_nonlinear_counts"].tolist(),
            "elapsed_ms": float(res["elapsed_ms"]),
        }
