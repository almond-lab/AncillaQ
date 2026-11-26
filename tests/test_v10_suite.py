"""Comprehensive verification suite for AncillaQ v1.0.0 C++20 native kernels, Python modules, and CLI."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest

import ancillaq
from ancillaq import (
    NATIVE_AVAILABLE,
    KmbTape,
    flip_graph_gf2_fast,
    dickson_symplectic_rank_fast,
    scan_kmb_conditions_fast,
    b23_plane_anneal_fast,
    GramTensorWeightSolver,
    LowRankResidualTracker,
    AnchoredSuperKickILS,
    L1PreservingColumnPruner,
    ErrorDiffusionTreeEncoder,
    ActiveSetBoundarySnap,
    RotationPruningGate,
    ArithmeticTaperGate,
    ConditionBitTracer,
    BijectiveTransformGatekeeper,
    BatchSizeOptimizer,
    CurveRankBound,
    CentroidDissector,
    DicksonCCZReducer,
    SharedOperandLeftoverBound,
    SpookyPebbleUndoAdder,
    TableTensor,
    inspect_table,
    SelectiveChainUnlocker,
    AutoSplitDispatcher,
    LinearMatroidParityPlanner,
    B23PlaneAnnealer,
    CostLedger,
    ExpensiveHMRProfiler,
    SprintRunner,
    fork_pool,
)
from ancillaq.cli import main as cli_main


def _square_worker(x: int) -> int:
    return x * x


def _eval_bilinear_tensor(u_masks, v_masks, w_masks, na, nb, nc):
    T = np.zeros((na, nb, nc), dtype=np.uint8)
    for um, vm, wm in zip(u_masks, v_masks, w_masks):
        um, vm, wm = int(um), int(vm), int(wm)
        for i in range(na):
            if not ((um >> i) & 1):
                continue
            for j in range(nb):
                if not ((vm >> j) & 1):
                    continue
                for k in range(nc):
                    if (wm >> k) & 1:
                        T[i, j, k] ^= 1
    return T


def test_version_and_native_available():
    assert ancillaq.__version__ == "1.0.0"
    assert NATIVE_AVAILABLE is True


def test_native_flip_graph_reduces_gf4_schoolbook_to_karatsuba():
    # GF(4) multiplication (x^2 + x + 1): schoolbook has rank 4, Karatsuba has rank 3!
    # a0*b0 -> c0 (u=1,v=1,w=1)
    # a0*b1 -> c1 (u=1,v=2,w=2)
    # a1*b0 -> c1 (u=2,v=1,w=2)
    # a1*b1 -> c0 ^ c1 (u=2,v=2,w=3)
    u = np.array([1, 1, 2, 2], dtype=np.uint64)
    v = np.array([1, 2, 1, 2], dtype=np.uint64)
    w = np.array([1, 2, 2, 3], dtype=np.uint64)
    T_orig = _eval_bilinear_tensor(u, v, w, 2, 2, 2)
    res = flip_graph_gf2_fast(u, v, w, steps=2000, restarts=4, seed=7, plus_prob=0.05)
    assert res["initial_rank"] == 4
    assert res["best_rank"] == 3
    T_new = _eval_bilinear_tensor(res["u_masks"], res["v_masks"], res["w_masks"], 2, 2, 2)
    assert np.array_equal(T_orig, T_new)


def test_native_dickson_symplectic_rank_exact_reconstruction():
    rng = np.random.default_rng(123)
    n = 8
    M = rng.integers(0, 2, size=(n, n), dtype=np.uint8)
    res = dickson_symplectic_rank_fast(M)
    P_orig = (M ^ M.T) & 1
    np.fill_diagonal(P_orig, 0)
    # Reconstruct P from symplectic pairs: sum_k (u_k v_k^T + v_k u_k^T) mod 2
    P_rec = np.zeros((n, n), dtype=np.uint8)
    for um, vm in zip(res["lhs_masks"], res["rhs_masks"]):
        u_vec = np.array([(int(um) >> i) & 1 for i in range(n)], dtype=np.uint8)
        v_vec = np.array([(int(vm) >> i) & 1 for i in range(n)], dtype=np.uint8)
        P_rec ^= (np.outer(u_vec, v_vec) ^ np.outer(v_vec, u_vec)) & 1
    assert np.array_equal(P_orig, P_rec)
    assert res["matrix_rank"] == 2 * res["symplectic_rank"]
    # Also test DicksonCCZReducer wrapper + safety check
    red = DicksonCCZReducer()
    r2 = red.reduce(M)
    assert r2["min_ccz_count"] == res["symplectic_rank"]


def test_native_scan_kmb_conditions_and_hmr_profiler():
    kmx = "\n".join([
        "BIT_STORE0 b0",
        "BIT_STORE1 b0 if b1",
        "BIT_STORE1 b0 if b2",
        "BIT_STORE1 b0 if b3",
        "PUSH_CONDITION if b0",
        "CCX q0 q1 q2",
        "CCZ q0 q1 q3",
        "CX q2 q3",
        "POP_CONDITION",
        "BIT_STORE0 b4",
        "BIT_INVERT b4 if b1",
        "PUSH_CONDITION if b4",
        "CCX q1 q2 q3",
        "POP_CONDITION",
        "HMR q4 b5",
        "PUSH_CONDITION if b5",
        "CCX q0 q1 q2",
        "CCX q1 q2 q3",
        "CCX q2 q3 q0",
        "POP_CONDITION",
    ])
    tape = KmbTape.from_circuit(kmx)
    raw = scan_kmb_conditions_fast(tape, top_blocks=8)
    assert raw["push_blocks_total"] == 3
    assert raw["or_accumulator_blocks"] == 1
    assert raw["xor_parity_blocks"] == 1
    assert raw["immediate_hmr_blocks"] == 1
    assert raw["conditional_cx_ops"] == 1

    traced = ConditionBitTracer().trace(tape, top_blocks=8)
    assert traced["has_global_dynamic_wire_perm"] is True
    kinds = {b["cond_bit"]: b for b in traced["top_blocks"]}
    assert kinds[0]["kind"] == "or_accumulator"
    assert abs(kinds[0]["est_pr_zero"] - 0.125) < 1e-12
    assert kinds[4]["kind"] == "xor_parity"
    assert abs(kinds[4]["est_pr_active"] - 0.5) < 1e-12
    assert kinds[5]["immediate_hmr"] is True

    hmr_prof = ExpensiveHMRProfiler().profile(tape, top_k=4)
    assert hmr_prof["immediate_hmr_blocks_total"] == 1
    assert hmr_prof["top_k_static_toffolis"] == 3
    assert abs(hmr_prof["top_k_expected_toffolis"] - 1.5) < 1e-12

    # Dickson safety gate must reject the span with conditional CX, and accept clean span
    red = DicksonCCZReducer()
    assert red.check_span_safety(tape, 0, len(tape))["safe_for_static_dickson"] is False
    clean_tape = KmbTape.from_circuit("CCZ q0 q1 q2\nCX q0 q1\nCCZ q1 q2 q3")
    assert red.check_span_safety(clean_tape)["safe_for_static_dickson"] is True


def test_gram_solver_and_low_rank_tracker_match_dense_to_machine_precision():
    rng = np.random.default_rng(17)
    N, R = 5, 6
    U = rng.normal(size=(R, N))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    W_true = rng.normal(size=(R, R))
    W_true = 0.5 * (W_true + W_true.T)
    P = (U[:, :, None] * U[:, None, :]).reshape(R, N * N)
    T_mat = P.T @ W_true @ P
    T_4d = T_mat.reshape(N, N, N, N)

    solver = GramTensorWeightSolver(U, target_tensor=T_4d)
    sol_exact = solver.solve_unregularized()
    assert sol_exact.residual_fro < 1e-11
    assert np.allclose(sol_exact.W, W_true, atol=1e-9)

    sol_l1 = solver.solve(l1_reg=1e-2, max_iter=300)
    assert sol_l1.l1_norm < sol_exact.l1_norm

    # Verify LowRankResidualTracker matches exact dense Frobenius norm on column updates
    W_pert = W_true + 0.1 * np.eye(R)
    tracker = LowRankResidualTracker(T_4d, U, W_pert)
    dense_init = float(np.linalg.norm(T_mat - P.T @ W_pert @ P))
    assert abs(tracker.residual_fro - dense_init) < 1e-11

    new_u = rng.normal(size=N)
    new_u /= np.linalg.norm(new_u)
    new_w = rng.normal(size=R)
    delta_info = tracker.eval_column_update(2, new_u, new_w)
    committed_fro = tracker.commit_column_update(2, new_u, new_w)
    assert abs(delta_info["new_residual_fro"] - committed_fro) < 1e-12

    U2 = U.copy(); U2[2] = new_u
    W2 = W_pert.copy(); W2[2, :] = new_w; W2[:, 2] = new_w
    P2 = (U2[:, :, None] * U2[:, None, :]).reshape(R, N * N)
    dense_after = float(np.linalg.norm(T_mat - P2.T @ W2 @ P2))
    assert abs(committed_fro - dense_after) < 1e-11


def test_gram_ils_pruner_error_diffusion_and_active_set():
    # AnchoredSuperKickILS
    target = np.array([0.2, -0.3, 0.1, 0.0])
    ils = AnchoredSuperKickILS(
        lambda x: float(np.sum((x - target) ** 2)),
        constraint_fn=lambda x: float(np.max(np.abs(x))) <= 2.0,
        seed=9,
    )
    res_ils = ils.run(np.array([0.8, 0.5, -0.6, 0.4]), kicks=12)
    assert res_ils.best_cost < res_ils.initial_cost
    with pytest.raises(ValueError):
        ils.run(np.array([5.0, 0.0, 0.0, 0.0]), kicks=2)

    # L1PreservingColumnPruner
    rng = np.random.default_rng(3)
    N, R = 4, 6
    U = rng.normal(size=(R, N))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    W = np.diag([2.0, 1.5, 1.0, 0.5, 0.01, 0.005])
    P = (U[:, :, None] * U[:, None, :]).reshape(R, N * N)
    T_4d = (P.T @ W @ P).reshape(N, N, N, N)
    pruned = L1PreservingColumnPruner(T_4d, l1_reg=1e-4).prune(U, target_rank=4)
    assert pruned["U_pruned"].shape == (4, N)
    assert pruned["residual_fro"] < 0.05

    # ErrorDiffusionTreeEncoder
    enc = ErrorDiffusionTreeEncoder(bits=8, value_range=1.0, diffusion=0.8)
    vals = np.linspace(0.01, 0.45, 32)
    out_enc = enc.encode(vals, sensitivities=np.ones(32), tolerance=0.05)
    assert out_enc["feasibility_gate"]["feasible"] is True
    assert out_enc["weighted_sum_error"] <= out_enc["naive_weighted_sum_error"] + 1e-12
    infeas = ErrorDiffusionTreeEncoder(bits=2, value_range=1.0).feasibility_gate(np.ones(64), tolerance=1e-4)
    assert infeas["feasible"] is False

    # ActiveSetBoundarySnap
    H = np.array([[4.0, 0.5, 0.0], [0.5, 3.0, 0.2], [0.0, 0.2, 2.0]])
    b = np.array([2.0, 0.05, -1.5])
    snap = ActiveSetBoundarySnap().solve(H, b, l1_reg=0.2)
    assert snap["kkt_residual"] < 1e-11
    assert snap["x"][1] == 0.0  # snapped cleanly to exact zero!


def test_gates_pruning_taper_bijective_and_batch():
    # RotationPruningGate
    rng = np.random.default_rng(11)
    N, M = 40, 6
    A = rng.choice([-1.0, 0.0, 1.0], size=(N, M))
    theta_true = np.array([0.25, 0.125, 0.0, 0.31, -0.19, 0.001])
    y = A @ theta_true
    rep = RotationPruningGate().screen(A, y, tolerances_turns=0.01)
    assert rep.baseline_feasible is True
    assert 2 in rep.droppable_indices
    assert 5 in rep.droppable_indices
    assert any(c["index"] == 0 for c in rep.clifford_snappable) or (0 in rep.droppable_indices)
    assert any(t["index"] == 1 for t in rep.t_snappable) or (1 in rep.droppable_indices)

    # ArithmeticTaperGate forbids ndiff == 0 no-op!
    taper = ArithmeticTaperGate()
    base = np.linspace(0.0, 1.0, 100)
    with pytest.raises(AssertionError):
        taper.verify(base, base.copy(), tolerance=0.01)
    ok = taper.verify(base, base + 1e-4, tolerance=1e-3)
    assert ok["passed"] is True and ok["ndiff"] == 100

    # BijectiveTransformGatekeeper
    gk = BijectiveTransformGatekeeper()
    go = gk.evaluate(base_qubits=40, base_toffolis=1000, delta_qubits=2, delta_toffolis_forward=-80, uncompute_multiplier=2.0)
    assert go["verdict"] == "GO"
    nogo = gk.evaluate(base_qubits=40, base_toffolis=1000, delta_qubits=10, delta_toffolis_forward=-10, uncompute_multiplier=2.0, qubit_cap=45)
    assert nogo["verdict"] == "NO_GO" and nogo["cap_violation"] is True

    # BatchSizeOptimizer
    bs = BatchSizeOptimizer().sweep(
        total_items=1024, base_qubits=380, bit_width=12,
        j_values=[1, 2, 3, 4, 8], lb_values=[0, 1, 2, 3, 4], qubit_cap=430,
    )
    assert bs["best"] is not None
    assert bs["best"]["qubits"] <= 430
    j3_rows = [r for r in bs["candidates"] if r["J"] == 3]
    assert all(not r["divisible"] and r["pad_slots"] > 0 for r in j3_rows)


def test_algebra_curve_centroid_shared_operand_and_spooky_pebble():
    cb = CurveRankBound()
    assert cb.bound(6)["upper_bound"] == 15
    assert cb.bound(12)["upper_bound"] == 42
    assert cb.bound(24)["upper_bound"] == 99

    # CentroidDissector on GF(4) multiplication tensor -> dim == 2 extension field!
    T_gf4 = _eval_bilinear_tensor([1, 1, 2, 2], [1, 2, 1, 2], [1, 2, 2, 3], 2, 2, 2)
    cd = CentroidDissector().dissect(T_gf4)
    assert cd["centroid_dim"] == 2
    assert cd["structure"] == "extension_field_gf2^2"

    # Direct sum of two independent 1x1x1 tensors -> Wedderburn splittable (idempotents > 0)!
    T_split = np.zeros((2, 2, 2), dtype=np.uint8)
    T_split[0, 0, 0] = 1
    T_split[1, 1, 1] = 1
    cd_split = CentroidDissector().dissect(T_split)
    assert cd_split["structure"] == "wedderburn_direct_sum_splittable"
    assert cd_split["nontrivial_idempotents_found"] >= 2

    # SharedOperandLeftoverBound
    so = SharedOperandLeftoverBound().analyze(12, leftover_quadratic_rank=10)
    assert so["pure_bilinear_pair_floor"] == 84
    assert so["best_mixed_target_ands"] <= so["naive_total_ands"]

    # SpookyPebbleUndoAdder DP
    sp = SpookyPebbleUndoAdder()
    r_full = sp.solve_dp(16, ancilla_cap=15)
    r_zero = sp.solve_dp(16, ancilla_cap=0)
    r_mid = sp.solve_dp(16, ancilla_cap=3)
    assert r_full["min_undo_toffolis"] == 0
    assert r_zero["min_undo_toffolis"] == 15
    assert 0 < r_mid["min_undo_toffolis"] < r_zero["min_undo_toffolis"]


def test_qrom_forensics_unlocker_dispatcher_planner_and_b23_annealer():
    # Construct 32-entry 6-bit table where bit 4 = bit 0 ^ bit 1 (affine relation!) and bit 5 = x_0 & x_1 (pure quadratic)
    N = 32
    words = np.zeros(N, dtype=np.uint64)
    for x in range(N):
        b0 = ((x & 1) & ((x >> 1) & 1) & ((x >> 2) & 1))
        b1 = (((x >> 1) & 1) & ((x >> 3) & 1) & ((x >> 4) & 1))
        b2 = ((x & 1) & ((x >> 2) & 1) & ((x >> 4) & 1))
        b3 = b0 ^ b1 ^ b2  # affine relation among nonlinear bits!
        b4 = b0 ^ b1       # another affine relation!
        b5 = (x & 1) & ((x >> 1) & 1)  # purely quadratic
        words[x] = b0 | (b1 << 1) | (b2 << 2) | (b3 << 3) | (b4 << 4) | (b5 << 5)

    prof = inspect_table(words, bit_width=6)
    assert prof["batches"][0]["free_affine_parity_bits"] == 2
    assert prof["batches"][0]["rk_nonsep"] == 4

    plan = LinearMatroidParityPlanner().plan(words, bit_width=6)
    assert len(plan["free_affine_eliminated_bits"]) == 2
    assert 5 in plan["quadratic_only_bits"]
    assert plan["quadratic_lovasz_and_bound"] == 1
    assert plan["effective_qroam_width"] == 3

    # B23PlaneAnnealer must reduce nonlinear weight and produce exact GF(2) inverse!
    ann = B23PlaneAnnealer().anneal(words, bit_width=6, steps=5000, restarts=2, seed=5)
    assert ann["best_nonlinear_weight"] < ann["initial_nonlinear_weight"]
    assert np.array_equal((ann["inverse_L"] @ ann["transform_L"]) & 1, np.eye(6, dtype=np.uint8))

    # SelectiveChainUnlocker
    un = SelectiveChainUnlocker().select([0.05, 0.265, 0.12, 0.04], [40, 30, 50, 20], budget_toffolis=50)
    assert 1 in un["unlocked_levels"]
    assert un["used_toffolis"] <= 50

    # AutoSplitDispatcher
    disp = AutoSplitDispatcher().dispatch(num_entries=256, bit_width=12, base_qubits=380, qubit_cap=440, planted_fraction=0.25)
    assert disp["recommended"] is not None
    assert disp["recommended"]["qubits"] <= 440


def test_sprint_ledger_runner_fork_pool_and_cli(tmp_path: Path, capsys):
    ledger = CostLedger(total_qubits=405, failure_prob=0.05)
    ledger.add_family("qrom_load", forward_toffolis=6000, reverse_toffolis=2500)
    ledger.add_family("givens_rot", forward_toffolis=3000, reverse_toffolis=1500)
    s = ledger.summary()
    assert s["total_mean_toffolis"] == 13000.0
    assert s["toffolis_per_qubit"] > 30.0
    assert s["toffolis_per_1pct_failure"] > 100.0

    runner = SprintRunner("demo_sprint", budget_min=30.0, continue_prob=0.70, hard_cap_min=60.0, max_iter_seconds=1.0)
    assert runner.check_iteration_speed(2.5, label="dense_D").action == "ABORT_SLOW_ITER"
    assert runner.evaluate_gate(best_score_boost=0.01, estimated_prob=0.40, elapsed_min_override=31.0).action == "PARK"
    assert runner.evaluate_gate(best_score_boost=0.01, estimated_prob=0.80, elapsed_min_override=31.0).action == "CONTINUE"
    assert runner.evaluate_gate(best_score_boost=0.01, estimated_prob=0.80, elapsed_min_override=61.0).action == "PARK"
    assert runner.evaluate_gate(best_score_boost=0.08, estimated_prob=0.90, elapsed_min_override=15.0).action == "PROMOTE"
    log_p = runner.write_log(tmp_path / "sprint_log.json")
    assert log_p.exists()

    with fork_pool(processes=2) as pool:
        vals = pool.map(_square_worker, [1, 2, 3, 4])
    assert vals == [1, 4, 9, 16]

    # CLI smoke tests for new v1.0 subcommands
    assert cli_main(["curve-bound", "--field-bits", "12"]) == 0
    out_cb = json.loads(capsys.readouterr().out)
    assert out_cb["upper_bound"] == 42

    assert cli_main(["batch-sweep", "--total-items", "64", "--base-qubits", "40", "--bit-width", "6", "--j-values", "1,2,4"]) == 0
    out_bs = json.loads(capsys.readouterr().out)
    assert out_bs["best"] is not None

    tbl_json = tmp_path / "tbl.json"
    tbl_json.write_text(json.dumps([0, 1, 3, 2, 4, 5, 7, 6]))
    assert cli_main(["inspect-table", str(tbl_json), "--bit-width", "3"]) == 0
    out_tbl = json.loads(capsys.readouterr().out)
    assert out_tbl["num_entries"] == 8
