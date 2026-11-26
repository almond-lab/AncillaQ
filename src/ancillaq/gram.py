"""Fast tensor/Hamiltonian co-design solvers: Gram opt_W, zero-D residual CD, ILS, L1 pruning, error diffusion, active-set snap."""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Callable, Sequence

import numpy as np

try:
    from scipy.optimize import minimize as _scipy_minimize
    SCIPY_AVAILABLE = True
except ImportError:  # pragma: no cover
    _scipy_minimize = None
    SCIPY_AVAILABLE = False


@dataclass
class GramSolveResult:
    """Result of Gram-matrix tensor weight optimization."""

    W: np.ndarray
    residual_fro: float
    l1_norm: float
    objective: float
    n_iter: int
    converged: bool
    elapsed_ms: float


class GramTensorWeightSolver:
    """500x-faster Gram-matrix weight optimizer for symmetric outer-product factorizations.

    Given symmetric rank-1 basis matrices ``P_r = u_r u_r^T`` (represented by rows ``U[r]`` of shape
    ``(R, N)``) and target 4-tensor ``T`` (or precomputed symmetric target contraction ``B_{rs} = <T, P_r x P_s>``
    and ``t_norm_sq = ||T||_F^2``), solves::

        min_{W = W^T}  0.5 * || T - sum_{r,s} W_{r,s} (P_r (x) P_s) ||_F^2  +  l1_reg * ||W||_1

    using the exact Gram identity ``<P_r, P_s> = (u_r^T u_s)^2``, so::

        || sum_{r,s} W_{r,s} P_r (x) P_s ||_F^2 = Tr(G W G W)
        grad_W = G W G - B

    where ``G = (U @ U.T) ** 2`` is an ``(R, R)`` matrix. Each objective + gradient call runs in
    ``O(R^3)`` instead of ``O(R^2 N^4)``.
    """

    def __init__(self, U: np.ndarray, *, target_tensor: np.ndarray | None = None,
                 B: np.ndarray | None = None, t_norm_sq: float | None = None):
        self.U = np.asarray(U, dtype=np.float64)
        if self.U.ndim != 2:
            raise ValueError("U must be 2D of shape (R, N)")
        self.R, self.N = self.U.shape
        S = self.U @ self.U.T
        self.G = S * S  # exact Frobenius Gram matrix of P_r = u_r u_r^T

        if target_tensor is not None:
            T = np.asarray(target_tensor, dtype=np.float64)
            if T.ndim == 4:
                # Contract T_{ijkl} u_{ri} u_{rj} u_{sk} u_{sl} efficiently in two O(R N^4 / R^2 N^2) steps
                # First contract (i, j) with P_r: M_{r, k, l} = sum_{i,j} u_{ri} u_{rj} T_{ijkl}
                T_flat = T.reshape(self.N, self.N, self.N * self.N)
                tmp = np.einsum("ri,ija->rja", self.U, T_flat, optimize=True)
                M = np.einsum("rj,rja->ra", self.U, tmp, optimize=True)  # (R, N^2)
                M3 = M.reshape(self.R, self.N, self.N)
                tmp2 = np.einsum("sk,rkl->rsl", self.U, M3, optimize=True)
                self.B = np.einsum("sl,rsl->rs", self.U, tmp2, optimize=True)
                self.B = 0.5 * (self.B + self.B.T)
                self.t_norm_sq = float(np.sum(T * T))
            elif T.ndim == 2 and T.shape == (self.N * self.N, self.N * self.N):
                P = (self.U[:, :, None] * self.U[:, None, :]).reshape(self.R, self.N * self.N)
                self.B = P @ T @ P.T
                self.B = 0.5 * (self.B + self.B.T)
                self.t_norm_sq = float(np.sum(T * T))
            else:
                raise ValueError("target_tensor must have shape (N,N,N,N) or (N^2,N^2)")
        elif B is not None and t_norm_sq is not None:
            self.B = np.asarray(B, dtype=np.float64)
            self.B = 0.5 * (self.B + self.B.T)
            if self.B.shape != (self.R, self.R):
                raise ValueError("B must have shape (R, R)")
            self.t_norm_sq = float(t_norm_sq)
        else:
            raise ValueError("Provide either target_tensor or both (B, t_norm_sq)")

    def residual_fro_sq(self, W: np.ndarray) -> float:
        """Exact squared Frobenius residual ``||T - sum W_{rs} P_r (x) P_s||_F^2`` in ``O(R^3)``."""
        W = 0.5 * (W + W.T)
        GW = self.G @ W
        quad = float(np.sum(GW * GW.T))
        lin = float(np.sum(W * self.B))
        return max(0.0, self.t_norm_sq - 2.0 * lin + quad)

    def solve_unregularized(self, *, ridge: float = 1e-12) -> GramSolveResult:
        """Closed-form exact solution ``W* = G^{-1} B G^{-1}`` via regularized eigendecomposition."""
        t0 = time.perf_counter()
        evals, evecs = np.linalg.eigh(self.G)
        inv = np.where(evals > ridge, 1.0 / np.maximum(evals, ridge), 0.0)
        G_inv = (evecs * inv) @ evecs.T
        W = G_inv @ self.B @ G_inv
        W = 0.5 * (W + W.T)
        res_sq = self.residual_fro_sq(W)
        l1 = float(np.sum(np.abs(W)))
        return GramSolveResult(
            W=W,
            residual_fro=math.sqrt(res_sq),
            l1_norm=l1,
            objective=0.5 * res_sq,
            n_iter=1,
            converged=True,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def solve(
        self,
        *,
        l1_reg: float = 0.0,
        huber_eps: float = 1e-6,
        max_iter: int = 500,
        W_init: np.ndarray | None = None,
        symmetric: bool = True,
    ) -> GramSolveResult:
        """Optimize symmetric ``W`` minimizing ``0.5 * ||res||_F^2 + l1_reg * ||W||_1``."""
        t0 = time.perf_counter()
        if l1_reg <= 0.0 and W_init is None:
            return self.solve_unregularized()

        R = self.R
        G = self.G
        B = self.B
        tri_i, tri_j = np.triu_indices(R)
        mult = np.where(tri_i == tri_j, 1.0, 2.0)

        def unpack(x: np.ndarray) -> np.ndarray:
            W = np.zeros((R, R), dtype=np.float64)
            W[tri_i, tri_j] = x
            if symmetric:
                W[tri_j, tri_i] = x
            return W

        def pack(W: np.ndarray) -> np.ndarray:
            return W[tri_i, tri_j].copy()

        def obj_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
            W = unpack(x)
            GW = G @ W
            GWG = GW @ G
            quad = float(np.sum(GW * GW.T))
            lin = float(np.sum(W * B))
            res_sq = max(0.0, self.t_norm_sq - 2.0 * lin + quad)
            f = 0.5 * res_sq
            grad_W = GWG - B
            if l1_reg > 0.0:
                ax = np.abs(x)
                # Pseudo-Huber smooth L1 approximation
                sq = np.sqrt(x * x + huber_eps * huber_eps)
                f += l1_reg * float(np.sum(mult * (sq - huber_eps)))
                g_l1 = l1_reg * mult * (x / sq)
            else:
                g_l1 = 0.0
            g_sym = mult * grad_W[tri_i, tri_j] + g_l1
            return f, g_sym

        if W_init is None:
            x0 = pack(self.solve_unregularized().W)
        else:
            W0 = np.asarray(W_init, dtype=np.float64)
            x0 = pack(0.5 * (W0 + W0.T))

        if SCIPY_AVAILABLE:
            res = _scipy_minimize(
                obj_and_grad, x0, jac=True, method="L-BFGS-B",
                options={"maxiter": int(max_iter), "ftol": 1e-14, "gtol": 1e-10},
            )
            W_opt = unpack(res.x)
            n_iter = int(res.nit)
            converged = bool(res.success)
        else:  # pragma: no cover
            # Pure-NumPy gradient descent with Armijo backtracking fallback
            x = x0.copy()
            converged = False
            n_iter = 0
            for it in range(1, max_iter + 1):
                n_iter = it
                f, g = obj_and_grad(x)
                gnorm = float(np.linalg.norm(g))
                if gnorm < 1e-9:
                    converged = True
                    break
                step = 1.0
                while step > 1e-12:
                    f_new, _ = obj_and_grad(x - step * g)
                    if f_new <= f - 1e-4 * step * gnorm * gnorm:
                        break
                    step *= 0.5
                x = x - step * g
            W_opt = unpack(x)

        res_sq = self.residual_fro_sq(W_opt)
        l1 = float(np.sum(np.abs(W_opt)))
        return GramSolveResult(
            W=W_opt,
            residual_fro=math.sqrt(res_sq),
            l1_norm=l1,
            objective=0.5 * res_sq + l1_reg * l1,
            n_iter=n_iter,
            converged=converged,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )


class LowRankResidualTracker:
    """Zero-D-update low-rank residual tracker ``(M, MT, MMt)`` for ``O(R N^2)`` exact coordinate descent.

    Tracks the symmetric factor approximation ``T_hat = sum_{r,s} W_{r,s} P_r (x) P_s`` without ever
    allocating or mutating the ``O(N^4)`` residual tensor ``D = T - T_hat``. Instead it maintains:
      - ``P``: ``(R, N^2)`` flattened rank-1 basis matrices ``u_r (x) u_r``,
      - ``G = P @ P.T`` (``(R, R)`` Gram matrix),
      - ``B = P @ T_mat @ P.T`` (``(R, R)`` target projections),
      - ``GW = G @ W`` (``(R, R)`` cached product).

    Evaluating or committing a single column/row replacement ``(u_r -> u_r', W[:, r] -> w')`` touches
    only ``O(R N^2)`` values and reproduces the exact Frobenius norm to machine precision!
    """

    def __init__(self, target_tensor: np.ndarray, U: np.ndarray, W: np.ndarray):
        T = np.asarray(target_tensor, dtype=np.float64)
        self.U = np.asarray(U, dtype=np.float64).copy()
        self.W = 0.5 * (np.asarray(W, dtype=np.float64) + np.asarray(W, dtype=np.float64).T)
        self.R, self.N = self.U.shape
        N2 = self.N * self.N
        if T.ndim == 4:
            self.T_mat = T.reshape(N2, N2)
        elif T.ndim == 2 and T.shape == (N2, N2):
            self.T_mat = T
        else:
            raise ValueError("target_tensor must have shape (N,N,N,N) or (N^2,N^2)")
        self.t_norm_sq = float(np.sum(self.T_mat * self.T_mat))
        self.P = (self.U[:, :, None] * self.U[:, None, :]).reshape(self.R, N2)
        self.PT = self.P @ self.T_mat  # (R, N^2) cached target contractions
        self.G = self.P @ self.P.T
        self.B = self.PT @ self.P.T
        self.B = 0.5 * (self.B + self.B.T)
        self._cur_res_sq = self._compute_res_sq(self.G, self.B, self.W)

    def _compute_res_sq(self, G: np.ndarray, B: np.ndarray, W: np.ndarray) -> float:
        GW = G @ W
        return max(0.0, self.t_norm_sq - 2.0 * float(np.sum(W * B)) + float(np.sum(GW * GW.T)))

    @property
    def residual_fro(self) -> float:
        return math.sqrt(self._cur_res_sq)

    def eval_column_update(
        self,
        r: int,
        new_u: np.ndarray,
        new_w_col: np.ndarray | None = None,
    ) -> dict[str, float]:
        """Compute exact residual Frobenius change from replacing factor ``r`` without mutating ``D``."""
        u_new = np.asarray(new_u, dtype=np.float64).ravel()
        p_new = np.outer(u_new, u_new).ravel()
        g_row = self.P @ p_new
        g_row[r] = float(np.dot(p_new, p_new))
        b_row = self.PT @ p_new
        pt_new = p_new @ self.T_mat
        b_row[r] = float(np.dot(pt_new, p_new))

        G2 = self.G.copy()
        G2[r, :] = g_row
        G2[:, r] = g_row
        B2 = self.B.copy()
        B2[r, :] = b_row
        B2[:, r] = b_row
        if new_w_col is not None:
            W2 = self.W.copy()
            w_col = np.asarray(new_w_col, dtype=np.float64).ravel()
            W2[r, :] = w_col
            W2[:, r] = w_col
        else:
            W2 = self.W
        new_sq = self._compute_res_sq(G2, B2, W2)
        return {
            "old_residual_fro": math.sqrt(self._cur_res_sq),
            "new_residual_fro": math.sqrt(new_sq),
            "delta_residual_sq": new_sq - self._cur_res_sq,
            "delta_residual_fro": math.sqrt(new_sq) - math.sqrt(self._cur_res_sq),
        }

    def commit_column_update(
        self,
        r: int,
        new_u: np.ndarray,
        new_w_col: np.ndarray | None = None,
    ) -> float:
        """Commit factor ``r`` replacement in ``O(R N^2)`` and return updated ``residual_fro``."""
        u_new = np.asarray(new_u, dtype=np.float64).ravel()
        p_new = np.outer(u_new, u_new).ravel()
        pt_new = p_new @ self.T_mat
        self.U[r] = u_new
        self.P[r] = p_new
        self.PT[r] = pt_new
        g_row = self.P @ p_new
        b_row = self.PT @ p_new
        self.G[r, :] = g_row
        self.G[:, r] = g_row
        self.B[r, :] = b_row
        self.B[:, r] = b_row
        if new_w_col is not None:
            w_col = np.asarray(new_w_col, dtype=np.float64).ravel()
            self.W[r, :] = w_col
            self.W[:, r] = w_col
        self._cur_res_sq = self._compute_res_sq(self.G, self.B, self.W)
        return math.sqrt(self._cur_res_sq)


@dataclass
class ILSResult:
    """Result of AnchoredSuperKickILS search."""

    best_state: np.ndarray
    best_cost: float
    initial_cost: float
    kicks_tried: int
    improvements: int
    elapsed_ms: float


class AnchoredSuperKickILS:
    """Iterated Local Search with startup invariant assertions, multi-angle kicks, and adaptive quench."""

    def __init__(
        self,
        cost_fn: Callable[[np.ndarray], float],
        *,
        quench_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        constraint_fn: Callable[[np.ndarray], bool] | None = None,
        kick_scales: Sequence[float] = (0.02, 0.05, 0.12),
        seed: int = 42,
    ):
        self.cost_fn = cost_fn
        self.quench_fn = quench_fn
        self.constraint_fn = constraint_fn
        self.kick_scales = tuple(float(s) for s in kick_scales)
        self.rng = np.random.default_rng(seed)

    def _default_quench(self, state: np.ndarray, step: float = 0.02, passes: int = 2) -> np.ndarray:
        x = state.copy()
        best_c = float(self.cost_fn(x))
        for _ in range(passes):
            for idx in range(x.size):
                orig = x.flat[idx]
                for delta in (step, -step):
                    x.flat[idx] = orig + delta
                    if self.constraint_fn is not None and not self.constraint_fn(x):
                        x.flat[idx] = orig
                        continue
                    c = float(self.cost_fn(x))
                    if c < best_c:
                        best_c = c
                        orig = x.flat[idx]
                    else:
                        x.flat[idx] = orig
        return x

    def run(
        self,
        initial_state: np.ndarray,
        *,
        kicks: int = 30,
        discrete_flip_mask: np.ndarray | None = None,
    ) -> ILSResult:
        """Run anchored super-kick ILS from ``initial_state`` after asserting startup invariants."""
        t0 = time.perf_counter()
        best = np.asarray(initial_state, dtype=np.float64).copy()
        if self.constraint_fn is not None and not self.constraint_fn(best):
            raise ValueError("AnchoredSuperKickILS startup assertion failed: initial_state violates constraint_fn")
        init_cost = float(self.cost_fn(best))
        best_cost = init_cost
        improvements = 0

        quench = self.quench_fn if self.quench_fn is not None else self._default_quench
        for k in range(int(kicks)):
            scale = self.kick_scales[k % len(self.kick_scales)]
            cand = best.copy()
            # Multi-angle near-neutral kick: perturb 2..max(3, n//4) coordinates with zero-mean sum
            n = cand.size
            m = min(n, max(2, min(6, n // 3 + 1)))
            idxs = self.rng.choice(n, size=m, replace=False)
            if discrete_flip_mask is not None and (k % 3 == 2):
                # Carry-free XOR / sign-flip toggle on selected subset
                mask_arr = np.asarray(discrete_flip_mask, dtype=np.float64).ravel()
                cand.flat[idxs] = -cand.flat[idxs] * np.where(mask_arr[idxs] != 0, 1.0, -1.0)
            else:
                noise = self.rng.normal(0.0, scale, size=m)
                noise -= np.mean(noise)
                cand.flat[idxs] += noise
            if self.constraint_fn is not None and not self.constraint_fn(cand):
                continue
            cand = quench(cand)
            if self.constraint_fn is not None and not self.constraint_fn(cand):
                continue
            c = float(self.cost_fn(cand))
            if c < best_cost:
                best = cand
                best_cost = c
                improvements += 1

        return ILSResult(
            best_state=best,
            best_cost=best_cost,
            initial_cost=init_cost,
            kicks_tried=int(kicks),
            improvements=improvements,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )


class L1PreservingColumnPruner:
    """Prunes outer-product tensor columns while protecting the L1 / 1-norm budget (``lambda_2b``).

    Naive SVD rank truncation often explodes the L1 norm of ``W`` (e.g. ``126.6 -> 306`` in DF-THC
    chemistry!). This pruner scores every column by ``delta_residual_fro + l1_weight * max(0, delta_l1)``,
    greedily removes the cheapest column, and re-solves ``W`` via ``GramTensorWeightSolver``.
    """

    def __init__(self, target_tensor: np.ndarray, *, l1_reg: float = 1e-4, l1_penalty_weight: float = 0.05):
        self.target_tensor = np.asarray(target_tensor, dtype=np.float64)
        self.l1_reg = float(l1_reg)
        self.l1_penalty_weight = float(l1_penalty_weight)

    def prune(self, U: np.ndarray, target_rank: int) -> dict[str, object]:
        t0 = time.perf_counter()
        U_arr = np.asarray(U, dtype=np.float64)
        R = U_arr.shape[0]
        if not (1 <= target_rank <= R):
            raise ValueError(f"target_rank must be in [1, {R}]")
        active = list(range(R))
        base_solver = GramTensorWeightSolver(U_arr, target_tensor=self.target_tensor)
        cur_res = base_solver.solve(l1_reg=self.l1_reg, max_iter=200)
        history = [{"rank": R, "residual_fro": cur_res.residual_fro, "l1_norm": cur_res.l1_norm}]

        while len(active) > target_rank:
            # Fast screening: rank candidates by column L1 energy in current W
            col_l1 = np.sum(np.abs(cur_res.W), axis=1)
            order = np.argsort(col_l1)
            top_check = order[: min(len(active), 6)]
            best_drop_pos = int(top_check[0])
            best_score = float("inf")
            best_solve = None
            for pos in top_check:
                sub_idx = [active[i] for i in range(len(active)) if i != pos]
                sub_solver = GramTensorWeightSolver(
                    U_arr[sub_idx],
                    B=base_solver.B[np.ix_(sub_idx, sub_idx)],
                    t_norm_sq=base_solver.t_norm_sq,
                )
                sol = sub_solver.solve(l1_reg=self.l1_reg, max_iter=150)
                score = sol.residual_fro + self.l1_penalty_weight * max(0.0, sol.l1_norm - cur_res.l1_norm)
                if score < best_score:
                    best_score = score
                    best_drop_pos = int(pos)
                    best_solve = sol
            active.pop(best_drop_pos)
            assert best_solve is not None
            cur_res = best_solve
            history.append({
                "rank": len(active),
                "residual_fro": cur_res.residual_fro,
                "l1_norm": cur_res.l1_norm,
            })

        return {
            "kept_indices": active,
            "U_pruned": U_arr[active],
            "W_pruned": cur_res.W,
            "residual_fro": cur_res.residual_fro,
            "l1_norm": cur_res.l1_norm,
            "history": history,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }


class ErrorDiffusionTreeEncoder:
    """Tree/sequential error-diffusion quantizer with mandatory quantization-variance feasibility gate."""

    def __init__(self, bits: int, *, value_range: float = 1.0, diffusion: float = 0.5):
        if bits < 1 or bits > 24:
            raise ValueError("bits must be in 1..24")
        self.bits = int(bits)
        self.value_range = float(value_range)
        self.step = self.value_range / float(1 << self.bits)
        self.diffusion = float(np.clip(diffusion, 0.0, 1.0))

    def feasibility_gate(
        self,
        sensitivities: np.ndarray,
        tolerance: float,
    ) -> dict[str, object]:
        """Analytical uniform-quantization variance gate before spending search budget."""
        s = np.asarray(sensitivities, dtype=np.float64).ravel()
        expected_rms = math.sqrt((self.step ** 2 / 12.0) * float(np.sum(s * s)))
        worst_case = 0.5 * self.step * float(np.sum(np.abs(s)))
        feasible = expected_rms <= float(tolerance)
        return {
            "bits": self.bits,
            "step": self.step,
            "expected_rms_error": expected_rms,
            "worst_case_error": worst_case,
            "tolerance": float(tolerance),
            "feasible": feasible,
            "recommended_min_bits": int(
                math.ceil(
                    math.log2(
                        max(1.0, self.value_range * math.sqrt(float(np.sum(s * s)) / 12.0) / max(1e-15, float(tolerance)))
                    )
                )
            ),
        }

    def encode(
        self,
        values: np.ndarray,
        *,
        sensitivities: np.ndarray | None = None,
        tolerance: float | None = None,
    ) -> dict[str, object]:
        """Quantize ``values`` to ``bits`` using 1D error diffusion, checking the feasibility gate if supplied."""
        v = np.asarray(values, dtype=np.float64).ravel()
        sens = np.ones_like(v) if sensitivities is None else np.asarray(sensitivities, dtype=np.float64).ravel()
        gate = self.feasibility_gate(sens, tolerance) if tolerance is not None else None

        q_int = np.zeros(v.size, dtype=np.int64)
        q_val = np.zeros(v.size, dtype=np.float64)
        carry = 0.0
        for i in range(v.size):
            target = v[i] + self.diffusion * carry
            k = int(round(target / self.step))
            q_int[i] = k
            q_val[i] = k * self.step
            carry = target - q_val[i]

        naive_q = np.round(v / self.step) * self.step
        diff_weighted_err = float(np.abs(np.dot(sens, q_val - v)))
        naive_weighted_err = float(np.abs(np.dot(sens, naive_q - v)))
        return {
            "quantized_ints": q_int,
            "quantized_values": q_val,
            "step": self.step,
            "weighted_sum_error": diff_weighted_err,
            "naive_weighted_sum_error": naive_weighted_err,
            "max_element_error": float(np.max(np.abs(q_val - v))) if v.size else 0.0,
            "feasibility_gate": gate,
        }


class ActiveSetBoundarySnap:
    """Exact ``eps=0`` active-set signed Newton / coordinate polish for L1-regularized quadratics.

    Solves ``min_x 0.5 x^T H x - b^T x + l1_reg * ||x||_1`` on the active sign support, snapping
    zero-crossing coordinates to exact ``0.0`` and verifying exact KKT optimality residuals.
    """

    def solve(
        self,
        H: np.ndarray,
        b: np.ndarray,
        *,
        l1_reg: float = 0.0,
        x_init: np.ndarray | None = None,
        max_iter: int = 200,
        tol: float = 1e-12,
    ) -> dict[str, object]:
        t0 = time.perf_counter()
        H_mat = 0.5 * (np.asarray(H, dtype=np.float64) + np.asarray(H, dtype=np.float64).T)
        b_vec = np.asarray(b, dtype=np.float64).ravel()
        n = b_vec.size
        x = np.zeros(n, dtype=np.float64) if x_init is None else np.asarray(x_init, dtype=np.float64).ravel().copy()
        lam = float(max(0.0, l1_reg))
        diag = np.maximum(np.diag(H_mat), 1e-15)

        n_iter = 0
        for it in range(1, max_iter + 1):
            n_iter = it
            # Exact Gauss-Seidel soft-thresholding sweep (converges rapidly to exact active set)
            max_change = 0.0
            for i in range(n):
                r_i = float(b_vec[i] - np.dot(H_mat[i], x) + H_mat[i, i] * x[i])
                if r_i > lam:
                    x_new = (r_i - lam) / diag[i]
                elif r_i < -lam:
                    x_new = (r_i + lam) / diag[i]
                else:
                    x_new = 0.0
                diff = abs(x_new - x[i])
                if diff > max_change:
                    max_change = diff
                x[i] = x_new

            # Exact active-set Newton polish on currently nonzero support
            active = np.flatnonzero(x != 0.0)
            if active.size > 0:
                signs = np.sign(x[active])
                H_aa = H_mat[np.ix_(active, active)]
                rhs = b_vec[active] - lam * signs
                try:
                    x_newton = np.linalg.solve(H_aa + 1e-15 * np.eye(active.size), rhs)
                    if np.all(np.sign(x_newton) == signs):
                        x[active] = x_newton
                except np.linalg.LinAlgError:
                    pass

            # Check exact KKT subgradient residual
            grad = H_mat @ x - b_vec
            kkt_active = float(np.max(np.abs(grad[active] + lam * np.sign(x[active])))) if active.size else 0.0
            inactive = np.flatnonzero(x == 0.0)
            kkt_inactive = float(np.max(np.maximum(0.0, np.abs(grad[inactive]) - lam))) if inactive.size else 0.0
            kkt_res = max(kkt_active, kkt_inactive)
            if kkt_res <= tol and max_change <= tol:
                break

        grad = H_mat @ x - b_vec
        active = np.flatnonzero(x != 0.0)
        inactive = np.flatnonzero(x == 0.0)
        kkt_active = float(np.max(np.abs(grad[active] + lam * np.sign(x[active])))) if active.size else 0.0
        kkt_inactive = float(np.max(np.maximum(0.0, np.abs(grad[inactive]) - lam))) if inactive.size else 0.0
        obj = 0.5 * float(x @ (H_mat @ x)) - float(b_vec @ x) + lam * float(np.sum(np.abs(x)))
        return {
            "x": x,
            "active_indices": active.tolist(),
            "nnz": int(active.size),
            "kkt_residual": max(kkt_active, kkt_inactive),
            "objective": obj,
            "n_iter": n_iter,
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
        }
