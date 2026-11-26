# AncillaQ v1.0.0 Co-Design & Optimization Playbook

AncillaQ v1.0.0 distills lessons from large-scale fault-tolerant circuit optimization across finite-field arithmetic (`GF(2^k)` / inverse-square-root), stochastic quantum decoders (`DQI`), and block-encoded quantum chemistry (`DF-THC` / Givens QROM).

## The Golden Rule: Kill-Switches Before Search

Never spend hours tuning a heuristic before running a 5-second mathematical gate:

1. **Condition-Bit Provenance (`ancillaq.gates.ConditionBitTracer` / `ancillaq condition-audit`)**
   - Scans 70M+ op `.kmb` circuits in `< 1s` via zero-copy C++20 `mmap`.
   - Separates `BIT_STORE0 + k * BIT_STORE1` **OR-accumulators** (`Pr(0) = 2^{-k}`) from `BIT_STORE0 + BIT_INVERT` **XOR parities** (`Pr(1) = 0.5`) and **immediate-HMR** repair blocks (`ancillaq hmr-profile`).
   - Flags `CX_IF` / `SWAP_IF` dynamic wire permutations that forbid naive static `CCZ` polynomial fusion.
2. **Minimax Rotation Pruning (`ancillaq.gates.RotationPruningGate`)**
   - Exact HiGHS `L_inf` LP certifying single-rotation drops, Clifford snaps (`0, 1/4, 1/2, 3/4` turns), and T-gate snaps (`k/8` turns).
3. **Mandatory No-Op Guard (`ancillaq.gates.ArithmeticTaperGate`)**
   - Asserts `ndiff > 0` before reporting error margins on any precision-tapering idea.
4. **Space-Time & Divisibility Gate (`ancillaq.gates.BijectiveTransformGatekeeper`, `BatchSizeOptimizer`)**
   - Explicitly prices width (`dScore/dQ`), uncomputation multiplier, `qubit_cap`, and `total_items % J != 0` zero-padding penalties.

## Macroscopic Solvers (`gram`, `algebra`, `qrom`)

- **`ancillaq.gram`**:
  - `GramTensorWeightSolver`: computes exact `G = (U @ U.T) ** 2` to solve symmetric outer-product weight updates in `O(R^3)` (`500×` faster than 4-tensor contraction).
  - `LowRankResidualTracker`: updates single factors `(u_r, W[:, r])` in `O(R N^2)` without allocating or mutating the `O(N^4)` residual tensor `D`.
  - `L1PreservingColumnPruner`: drops low-value rank-1 columns while guarding the L1 / `lambda` norm against SVD blowups.
  - `ErrorDiffusionTreeEncoder`: enforces an analytical quantization-variance feasibility gate before encoding Givens/rotation trees.
  - `ActiveSetBoundarySnap`: exact `eps=0` KKT active-set Newton polish for L1-regularized quadratics.
- **`ancillaq.algebra`**:
  - `CurveRankBound` + `CentroidDissector` + C++20 `flip_graph_gf2_fast`: benchmark against Chudnovsky-Chudnovsky / Cenk-Özbudak bounds, detect extension fields or Wedderburn block splits via the `GF(2)` centroid, then search the Kauers-Moosbauer flip graph with OpenMP plus-escapes.
  - `DicksonCCZReducer`: exact minimum `CCZ` count `rank(M + M^T)/2` gated by `check_span_safety()`.
  - `SpookyPebbleUndoAdder`: exact checkpoint DP for adaptive carry-repayment reverse adders under ancilla caps.
- **`ancillaq.qrom`**:
  - `inspect_table` + `LinearMatroidParityPlanner` + `B23PlaneAnnealer` + `AutoSplitDispatcher` + `SelectiveChainUnlocker`: profile dead slots, parity basis `H_k`, nonlinear ANF rank, bit-parallel `GF(2)` output-basis compression, and curvature-weighted tree unlocking.

## Disciplined Sprint Governance (`ancillaq.sprint`)

- Track every family's forward/reverse Toffolis, marginal qubit price (`toffolis_per_qubit`), and failure penalty (`toffolis_per_1pct_failure`) in `CostLedger`.
- Timebox speculative ideas with `SprintRunner(budget_min=30, continue_prob=0.70, hard_cap_min=60)` and guard inner loops with `check_iteration_speed`.
- Use `fork_pool` on Linux / Python 3.14 to avoid `forkserver` pickling stalls and BLAS thread oversubscription.
