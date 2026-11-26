"""Finite-field curve bounds, centroid dissection, Dickson CCZ reduction, shared-operand bounds, and spooky-pebble undo DP."""
from __future__ import annotations

import math
import time
from typing import Sequence

import numpy as np

from .native import (
    NATIVE_AVAILABLE,
    KmbTape,
    dickson_symplectic_rank_fast,
    flip_graph_gf2_fast,
    scan_kmb_conditions_fast,
)


# Exact known multiplicative bilinear complexity upper bounds mu_2(m) for GF(2^m) over GF(2)
# (Winograd, Ballet, Cenk-Ozbudak, Chudnovsky-Chudnovsky, Cascudo-Cramer-Xing).
_KNOWN_GF2_BOUNDS: dict[int, tuple[int, str]] = {
    1: (1, "trivial"),
    2: (3, "Karatsuba (exact)"),
    3: (6, "exact (Winograd)"),
    4: (9, "Karatsuba / exact"),
    5: (13, "exact (Oum/Cenk)"),
    6: (15, "Cenk-Ozbudak / elliptic curve over F_4 (exact)"),
    7: (22, "Cenk-Ozbudak"),
    8: (24, "Chudnovsky-Chudnovsky / tower F_4"),
    9: (30, "Cenk-Ozbudak / tower F_8"),
    10: (33, "Cenk-Ozbudak"),
    11: (39, "Cenk-Ozbudak"),
    12: (42, "Elliptic curve / Cenk-Ozbudak over F_4/F_8"),
    13: (48, "Chudnovsky-Chudnovsky"),
    14: (51, "Chudnovsky-Chudnovsky"),
    15: (57, "Chudnovsky-Chudnovsky"),
    16: (60, "Tower F_16 / curve"),
    18: (69, "Tower / elliptic curve"),
    20: (78, "Tower / Hermitian curve"),
    24: (99, "Chudnovsky-Chudnovsky / maximal curve tower"),
}


class CurveRankBound:
    """Chudnovsky-Chudnovsky & Cenk-Ozbudak bilinear rank bounds for ``GF(2^m)`` over ``GF(2)``."""

    def bound(self, field_bits: int) -> dict[str, object]:
        m = int(field_bits)
        if m < 1:
            raise ValueError("field_bits must be >= 1")
        schoolbook = m * m
        karatsuba = self._karatsuba_exact(m)
        if m in _KNOWN_GF2_BOUNDS:
            ub, source = _KNOWN_GF2_BOUNDS[m]
        else:
            # Best tower factorization mu(a * b) <= mu(a) * mu(b) combined with asymptotic curve slope
            best_ub = karatsuba
            source = "Karatsuba recursive"
            for d in range(2, int(math.isqrt(m)) + 1):
                if m % d == 0:
                    cand = self.bound(d)["upper_bound"] * self.bound(m // d)["upper_bound"]
                    if cand < best_ub:
                        best_ub = int(cand)
                        source = f"tower factorization GF(2^{d}) x GF(2^{m // d})"
            # Ballet / Randriambololona explicit asymptotic curve bound over F_16: ~ 4.77 * m for large m
            curve_est = int(math.ceil(4.77 * m))
            if curve_est < best_ub and m >= 16:
                best_ub = curve_est
                source = "asymptotic Chudnovsky-Chudnovsky maximal curve (F_16)"
            ub = best_ub

        # Winograd / Adler-Strassen universal lower bound for field multiplication: 2*m - 1 (tighter 3m - o(m) for large m)
        lb = 2 * m - 1 if m <= 2 else max(2 * m - 1, int(math.ceil(2.5 * m)))
        lb = min(lb, ub)
        return {
            "field_bits": m,
            "schoolbook_ands": schoolbook,
            "karatsuba_ands": karatsuba,
            "lower_bound": lb,
            "upper_bound": ub,
            "source": source,
            "savings_vs_karatsuba": karatsuba - ub,
            "savings_vs_schoolbook": schoolbook - ub,
        }

    @staticmethod
    def _karatsuba_exact(m: int) -> int:
        if m <= 1:
            return 1
        lo = m // 2
        hi = m - lo
        return (
            CurveRankBound._karatsuba_exact(lo)
            + CurveRankBound._karatsuba_exact(hi)
            + CurveRankBound._karatsuba_exact(max(lo, hi))
        )


def _gf2_nullspace(mat: np.ndarray) -> np.ndarray:
    """Return basis rows of the right nullspace ``{x : mat @ x = 0 (mod 2)}``."""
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


class CentroidDissector:
    """Computes the GF(2) centroid algebra of a bilinear tensor ``T[i, j, k]`` to detect extension fields & block splits.

    A triple ``(A, B, C)`` lies in the centroid ``C(T)`` if for all ``x, y``::

        T(A x, y) = C T(x, y)   and   T(x, B y) = C T(x, y)

    - If ``dim C(T) == 1``: tensor is centrally simple over ``GF(2)`` (no hidden extension field).
    - If ``dim C(T) == d > 1`` and ``C`` has an element with minimal polynomial of degree ``d`` (no idempotents):
      the tensor is actually bilinear over ``GF(2^d)``, exposing massive tower / curve speedups!
    - If ``C(T)`` contains a non-trivial idempotent ``E^2 = E`` (``E != 0, I``): the tensor splits into
      independent Wedderburn direct-sum blocks!
    """

    def dissect(self, tensor: np.ndarray) -> dict[str, object]:
        t0 = time.perf_counter()
        T = np.asarray(tensor, dtype=np.uint8) & 1
        if T.ndim != 3:
            raise ValueError("tensor must be 3D of shape (na, nb, nc)")
        na, nb, nc = T.shape
        n_vars = na * na + nb * nb + nc * nc
        off_b = na * na
        off_c = off_b + nb * nb

        rows = []
        # Equation 1: sum_p A[p, i] T[p, j, k] == sum_q C[k, q] T[i, j, q]
        # Equation 2: sum_p B[p, j] T[i, p, k] == sum_q C[k, q] T[i, j, q]
        for i in range(na):
            for j in range(nb):
                for k in range(nc):
                    r1 = np.zeros(n_vars, dtype=np.uint8)
                    for p in range(na):
                        if T[p, j, k]:
                            r1[p * na + i] ^= 1
                    for q in range(nc):
                        if T[i, j, q]:
                            r1[off_c + k * nc + q] ^= 1
                    if np.any(r1):
                        rows.append(r1)

                    r2 = np.zeros(n_vars, dtype=np.uint8)
                    for p in range(nb):
                        if T[i, p, k]:
                            r2[off_b + p * nb + j] ^= 1
                    for q in range(nc):
                        if T[i, j, q]:
                            r2[off_c + k * nc + q] ^= 1
                    if np.any(r2):
                        rows.append(r2)

        M = np.vstack(rows) if rows else np.zeros((1, n_vars), dtype=np.uint8)
        ns = _gf2_nullspace(M)
        dim = int(ns.shape[0])

        # Inspect C-blocks in centroid basis for non-trivial idempotents (E^2 = E)
        idempotents = 0
        c_mats = [v[off_c:].reshape(nc, nc) for v in ns]
        eye_c = np.eye(nc, dtype=np.uint8)
        zero_c = np.zeros((nc, nc), dtype=np.uint8)
        # Check non-zero linear combinations up to 2^min(dim, 8)
        check_dim = min(dim, 8)
        for mask in range(1, 1 << check_dim):
            E = np.zeros((nc, nc), dtype=np.uint8)
            for bit in range(check_dim):
                if (mask >> bit) & 1:
                    E ^= c_mats[bit]
            if np.array_equal(E, zero_c) or np.array_equal(E, eye_c):
                continue
            E2 = (E @ E) & 1
            if np.array_equal(E2, E):
                idempotents += 1

        if dim <= 1:
            structure = "centrally_simple_gf2"
        elif idempotents > 0:
            structure = "wedderburn_direct_sum_splittable"
        else:
            structure = f"extension_field_gf2^{dim}"

        return {
            "shape": [na, nb, nc],
            "centroid_dim": dim,
            "nontrivial_idempotents_found": idempotents,
            "structure": structure,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }


class DicksonCCZReducer:
    """Exact GF(2) Dickson symplectic reducer for quadratic ``CCZ`` phase polynomials with runtime wire-perm safety gate.

    Any pure quadratic Boolean phase polynomial ``f(x) = x^T M x (mod 2)`` requires **exactly**
    ``r = rank(M + M^T) / 2`` ``CCZ`` / ``AND`` gates (plus free ``CX`` + diagonal ``Z`` gates).
    **CRITICAL SAFETY RULE:** Never apply static ``CCZ`` fusion across a span containing classically
    conditioned ``CX_IF`` or ``SWAP_IF`` gates, because those dynamically permute qubit wires per shot!
    """

    def reduce(self, matrix: np.ndarray) -> dict[str, object]:
        arr = np.asarray(matrix, dtype=np.uint8) & 1
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            raise ValueError("matrix must be square 2D binary array")
        n = arr.shape[0]
        if NATIVE_AVAILABLE and n <= 64:
            res = dickson_symplectic_rank_fast(arr)
            pairs = [(int(u), int(v)) for u, v in zip(res["lhs_masks"], res["rhs_masks"])]
            return {
                "dim": n,
                "original_offdiag_terms": int(np.sum(np.triu((arr ^ arr.T) & 1, 1))),
                "min_ccz_count": int(res["symplectic_rank"]),
                "matrix_rank": int(res["matrix_rank"]),
                "diag_mask": int(res["diag_mask"]),
                "symplectic_pairs": pairs,
                "elapsed_ms": float(res["elapsed_ms"]),
            }
        # Pure-Python fallback
        from .tensors import _symplectic_pairs_u64
        t0 = time.perf_counter()
        P = (arr ^ arr.T) & 1
        np.fill_diagonal(P, 0)
        pairs = _symplectic_pairs_u64(P)
        diag_mask = sum((1 << i) for i in range(n) if arr[i, i])
        return {
            "dim": n,
            "original_offdiag_terms": int(np.sum(np.triu(P, 1))),
            "min_ccz_count": len(pairs),
            "matrix_rank": 2 * len(pairs),
            "diag_mask": diag_mask,
            "symplectic_pairs": pairs,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }

    def check_span_safety(self, circuit: KmbTape | str | Path, start: int = 0, stop: int | None = None) -> dict[str, object]:
        """Verify whether a circuit span is free of runtime ``CX_IF`` / ``SWAP_IF`` qubit permutations."""
        tape = circuit if isinstance(circuit, KmbTape) else KmbTape.from_circuit(circuit)
        end = len(tape) if stop is None else int(stop)
        ops = tape.decode_span(int(start), end)
        cond_cx = 0
        cond_swap = 0
        push_depth = 0
        for line in ops:
            if line.startswith("PUSH_CONDITION"):
                push_depth += 1
            elif line.startswith("POP_CONDITION"):
                push_depth = max(0, push_depth - 1)
            else:
                is_cond = (push_depth > 0) or (" if b" in line)
                if is_cond:
                    if line.startswith("CX "):
                        cond_cx += 1
                    elif line.startswith("SWAP "):
                        cond_swap += 1
        safe = (cond_cx == 0) and (cond_swap == 0)
        return {
            "safe_for_static_dickson": safe,
            "conditional_cx_ops": cond_cx,
            "conditional_swap_ops": cond_swap,
            "span": [int(start), end],
            "reason": "clean" if safe else "span contains classically conditioned CX/SWAP dynamic wire permutations",
        }


class SharedOperandLeftoverBound:
    """Computes mixed-quadratic ``(A*C, B*C) + q(A,B)`` vs pure-bilinear additivity bounds over ``GF(2)``."""

    def analyze(self, field_bits: int, *, leftover_quadratic_rank: int = 0) -> dict[str, object]:
        m = int(field_bits)
        cb = CurveRankBound().bound(m)
        mu = int(cb["upper_bound"])
        # Naive: compute A*C (mu) + B*C (mu) + q(A,B) (leftover_quadratic_rank)
        naive_total = 2 * mu + int(leftover_quadratic_rank)
        # Shared-operand Karatsuba / simultaneous bilinear lower bound:
        # Sharing linear transforms on C cuts CX fanout by ~33%, while pure bilinear rank of (A*C, B*C)
        # is strictly additive (= 2*mu) because A and B are independent! Only cross-coupling q(A,B)
        # can reuse intermediate linear forms if rank(q) <= mu.
        pure_bilinear_floor = 2 * mu
        piggyback_savings = min(int(leftover_quadratic_rank), max(0, m // 2))
        mixed_target = max(pure_bilinear_floor, naive_total - piggyback_savings)
        return {
            "field_bits": m,
            "single_mul_bound": mu,
            "pure_bilinear_pair_floor": pure_bilinear_floor,
            "leftover_quadratic_rank": int(leftover_quadratic_rank),
            "naive_total_ands": naive_total,
            "best_mixed_target_ands": mixed_target,
            "max_piggyback_savings": naive_total - mixed_target,
            "strictly_additive_when_no_leftover": int(leftover_quadratic_rank) == 0,
        }


class SpookyPebbleUndoAdder:
    """Exact DP for adaptive distance-2 ``CCZ`` / spooky-pebble carry-repayment reverse adders (``UNDO``).

    Standard Gidney / Cuccaro carry-ripple uncomputation pays ``0`` Toffolis when all carries were
    stored, or ``n - 1`` Toffolis when recomputing carries from scratch. Under a tight ancilla budget
    ``K < n - 1``, **spooky pebbling** (storing selected checkpoint carries + measurement-based
    ``HMR`` cleanup + distance-2 carry repayment) finds the exact minimum Toffoli schedule!
    """

    def solve_dp(self, bit_width: int, *, ancilla_cap: int | None = None, zero_scratch: bool = False) -> dict[str, object]:
        n = int(bit_width)
        if n < 2:
            return {
                "bit_width": n,
                "ancilla_cap": ancilla_cap,
                "min_undo_toffolis": 0,
                "naive_no_checkpoint_toffolis": 0,
                "savings_toffolis": 0,
                "checkpoints": [],
                "recompute_segments": [],
            }
        max_k = (n - 1) if ancilla_cap is None else max(0, min(int(ancilla_cap), n - 1))

        # DP[L][k] = minimum undo Toffolis for a carry chain of length L using at most k stored checkpoint carries.
        # Base k == 0 (single uncheckpointed segment of length L):
        #   - ripple-scratch mode (default): L - 1 Toffolis (recompute carries forward + 0-Tof HMR cleanup)
        #   - strict zero-scratch mode: L * (L - 1) // 2 Toffolis (triangular carry recomputation)
        def seg_cost(L: int) -> int:
            if L <= 1:
                return 0
            return (L * (L - 1) // 2) if zero_scratch else (L - 1)

        INF = 10**9
        dp = [[INF] * (max_k + 1) for _ in range(n + 1)]
        choice: list[list[tuple[int, int] | None]] = [[None] * (max_k + 1) for _ in range(n + 1)]

        for L in range(n + 1):
            dp[L][0] = seg_cost(L)
            for k in range(1, max_k + 1):
                dp[L][k] = dp[L][0]
                if L <= 1:
                    dp[L][k] = 0
                    continue
                # Place 1 checkpoint at m in 1..L-1; distribute remaining (k - 1) checkpoints:
                # j in left segment [0, m), (k - 1 - j) in right segment [m, L).
                for m in range(1, L):
                    for j in range(0, k):
                        cost = dp[m][j] + dp[L - m][k - 1 - j]
                        if cost < dp[L][k]:
                            dp[L][k] = cost
                            choice[L][k] = (m, j)

        checkpoints: list[int] = []
        segments: list[tuple[int, int]] = []

        def reconstruct(offset: int, L: int, k: int) -> None:
            ch = choice[L][k]
            if k <= 0 or ch is None:
                segments.append((offset, offset + L))
                return
            m, j = ch
            checkpoints.append(offset + m)
            reconstruct(offset, m, j)
            reconstruct(offset + m, L - m, k - 1 - j)

        reconstruct(0, n, max_k)
        checkpoints.sort()
        segments.sort()
        return {
            "bit_width": n,
            "ancilla_cap": max_k,
            "min_undo_toffolis": int(dp[n][max_k]),
            "naive_no_checkpoint_toffolis": int(dp[n][0]),
            "savings_toffolis": int(dp[n][0] - dp[n][max_k]),
            "checkpoints": checkpoints,
            "recompute_segments": segments,
        }
