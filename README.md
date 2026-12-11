# AncillaQ

**Algorithmic Co-Design, Algebraic Kill-Switches & Ultra-Low-Latency Quantum Circuit Optimization on Kickmix.**

*(Formerly **Strata** — renamed to **AncillaQ** with the v1.0.0 release.)*

Developed by **[Almond Quantum](https://almond.org)** · [Announcement & Benchmarks](https://almond.org/writing/announcing-ancillaq) · [Design Patterns Part 1](https://almond.org/writing/quantum-circuit-design-patterns-1) · [Part 2](https://almond.org/writing/quantum-circuit-design-patterns-2)

AncillaQ helps researchers and autonomous agents discover structural quantum-circuit optimizations across the **classical-quantum boundary**, rule out dead ends in seconds with exact mathematical kill-switches, and screen thousands of candidate rewrites per second in a compiled C++20 / OpenMP memory-mapped workspace.

## Start in 5 Minutes (`AncillaQ v1.0.0`)

From a source checkout with Python 3.11+, a C++20 compiler, and a compatible Kickmix wheel:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[test]'
.venv/bin/ancillaq benchmark-latency --ops 100000 --qubits 48 --cones 16
.venv/bin/ancillaq curve-bound --field-bits 12
.venv/bin/python -m ancillaq.examples.field_product
```

Read the [v1.0 Co-Design Playbook](docs/PLAYBOOK-V1-CO-DESIGN.md) and the [5-Minute Quickstart](docs/QUICKSTART-5MIN.md) to run fast kill-switches first, open a hot `ancillaq.Session` on any `.kmb` or `.kmx` circuit, audit condition-bit probabilities and immediate-`HMR` repair blocks in `< 1s`, optimize symmetric tensor weights `500×` faster via exact Gram matrices, and verify edits via checkpointed 256-lane causal-cone replay.

## v1.0.0 Architecture & Playbooks

| Optimization Layer | AncillaQ `v1.0.0` Modules & Native Kernels | Playbook |
| :--- | :--- | :--- |
| **1. Fast Kill-Switches (`< 10s`)** | `RotationPruningGate` (HiGHS minimax LP), `ArithmeticTaperGate` (`ndiff > 0` no-op guard), `ConditionBitTracer` (`OR` vs `XOR` vs `HMR`), `BijectiveTransformGatekeeper`, `BatchSizeOptimizer` | [PLAYBOOK-V1-CO-DESIGN.md](docs/PLAYBOOK-V1-CO-DESIGN.md) |
| **2. Tensor & Hamiltonian Co-Design** | `GramTensorWeightSolver` (`500×` Gram `opt_W`), `LowRankResidualTracker` (zero-`D` CD), `AnchoredSuperKickILS`, `L1PreservingColumnPruner`, `ErrorDiffusionTreeEncoder`, `ActiveSetBoundarySnap`, `BoundarySlider`, `GaugeSweep`, `CompensatedTruncator` | [PLAYBOOK-V1-CO-DESIGN.md](docs/PLAYBOOK-V1-CO-DESIGN.md), [PLAYBOOK-COFIT.md](docs/PLAYBOOK-COFIT.md) |
| **3. Finite-Field, Symplectic & Pebble Algebra** | `flip_graph_gf2_fast` (C++20 OpenMP + plus-escape), `CurveRankBound`, `CentroidDissector`, `DicksonCCZReducer` (with `CX_IF`/`SWAP_IF` safety check), `SharedOperandLeftoverBound`, `SpookyPebbleUndoAdder` | [PLAYBOOK-V1-CO-DESIGN.md](docs/PLAYBOOK-V1-CO-DESIGN.md), [PLAYBOOK-BOUNDARY-TENSORS.md](docs/PLAYBOOK-BOUNDARY-TENSORS.md) |
| **4. QROM Forensics & Basis Compression** | `TableTensor`, `inspect_table`, `SelectiveChainUnlocker`, `AutoSplitDispatcher`, `LinearMatroidParityPlanner`, `B23PlaneAnnealer` (C++20 bit-parallel ANF annealer) | [PLAYBOOK-V1-CO-DESIGN.md](docs/PLAYBOOK-V1-CO-DESIGN.md) |
| **5. MBU, Peak Width & Wire Loans** | `demolish_and_piggyback`, `fit_multi_cut_phase`, `hoist_hmr_across_swaps`, `ScoreModel`, `ShapeExplorer`, `solve_mbu_pebble_schedule`, `find_affine_wire_loans` | [PLAYBOOK-MBU-PHASE.md](docs/PLAYBOOK-MBU-PHASE.md), [PLAYBOOK-SHAPES-PEBBLING.md](docs/PLAYBOOK-SHAPES-PEBBLING.md) |
| **6. Native Runtime & Sprint Governance** | `KmbTape`, `BitSlicedSim`, `Session.funnel`, `compose_kmb_fast`, `scan_kmb_conditions_fast`, `CostLedger`, `ExpensiveHMRProfiler`, `SprintRunner`, `fork_pool` | [LATENCY-ARCHITECTURE.md](docs/LATENCY-ARCHITECTURE.md) |

### New v1.0.0 CLI Subcommands

```sh
ancillaq condition-audit circuit.kmb --top 16
ancillaq hmr-profile circuit.kmb --top 16
ancillaq curve-bound --field-bits 24
ancillaq batch-sweep --total-items 1024 --base-qubits 380 --bit-width 12 --j-values 1,2,4,8,16 --qubit-cap 430
ancillaq inspect-table table.json --bit-width 12
ancillaq flip-graph tensor_masks.json --steps 20000 --restarts 8
```

## Compare two generator designs

The [example source](src/ancillaq/examples/field_product.py) implements the same GF(4) multiply-accumulate stage with schoolbook and Karatsuba multiplication. Each preserves the two inputs and works for every incoming accumulator. The exact check covers 64 cases per algorithm. At six qubits the generators use four and three Toffolis respectively. This measures the example stage.

For your own generator, [follow one stage from source to a verified candidate](docs/GENERATOR-WORKFLOW.md). Include the cost of any new representation, its consumer and the return path before projecting a score gain. For a runnable end-to-end project with a verifier and replay, see the [structural example](#original-structural-example). For work starting from compiled bytes, see [circuit-file analysis and optimization](#circuit-file-analysis-and-optimization).

## Documentation

- [5-minute quickstart](docs/QUICKSTART-5MIN.md) and [v0.7 latency architecture](docs/LATENCY-ARCHITECTURE.md): zero-copy `.kmb` indexing, hot `Session` workspace, and 4-tier candidate screening.
- Co-design playbooks: [numerical co-fitting](docs/PLAYBOOK-COFIT.md), [minimax truncation refitting](docs/PLAYBOOK-TRUNCATION-LP.md), [shapes, pebbling & wire loans](docs/PLAYBOOK-SHAPES-PEBBLING.md), [MBU & multi-cut phase](docs/PLAYBOOK-MBU-PHASE.md), and [boundary `BIT_*`, projective `GF(2^k)` & tensors](docs/PLAYBOOK-BOUNDARY-TENSORS.md).
- [Generator workflow](docs/GENERATOR-WORKFLOW.md) for a stage contract, a tiny exact check, and a complete cost estimate.
- [Twenty submitted circuit episodes](benchmarks/v05-transfer/README.md) and [issue-by-issue fixes](docs/POST-0.4.2-FIXES.md).
- [v0.5 automatic discovery](docs/V0.5-DISCOVERY.md): whole-function candidates, symbolic scaling, representation costs, measurement debts and release gates.
- [v0.5 measurement semantics](docs/V0.5-MEASUREMENTS.md): outcome-aware costs and bounded exact verification.
- [Small-first research](docs/SMALL-FIRST.md): tiny exact prototypes, scaling evidence, bounded full builds and final-only expensive checks; default guidance for connected agents.
- [Useful in ten minutes](docs/TEN-MINUTES.md): wrap an existing script, run a sweep and hand the results to your agent, without writing an adapter.
- [v0.4 experiment workflow](docs/V0.4-WORKFLOW.md): checkpoints, owned cancellation, verified artifacts, calibrated screening, continuation policies and the research loop.
- [v0.4 design rationale](docs/V0.4-PLAN.md): the time breakdown, delivery priorities and acceptance questions behind the experiment workflow.
- [v0.3 workflow and examples](docs/V0.3-GUIDE.md): the AncillaQ–agent loop, construction search, finite domains and bounded scans.
- [Measured lookups](docs/MEASURED-LOOKUPS.md), [kernel recovery](docs/KERNEL-RECOVERY.md), and [seeded tensor search](docs/TENSOR-SEARCH.md): clean resets, HMR-preserving table construction, paid skeletons and real-size decomposition seeds.
- [v0.3 research limits](docs/V0.3-RESEARCH-LIMITS.md): verified capabilities versus remaining research.
- [Candidate benchmarks](docs/V0.3-CANDIDATE-BENCHMARK.md): million-scale native execution and analysis-guided versus unguided proposals, with separate counts and scope.
- [Numeric candidates and pipelines](docs/V0.3-NUMERIC-CANDIDATES.md): common array format, calibrated scoring, gradients and reusable fitting/rounding stages.
- [Numeric studies](docs/V0.3-NUMERIC-STUDIES.md), [models](docs/V0.3-NUMERIC-MODELS.md), and [checkpointed jobs](docs/V0.3-NUMERIC-JOBS.md): error budgets, shape prices, uncertainty, bounds, experiment sharing and safe-candidate/bet accounting.
- [Getting started](docs/GETTING-STARTED.md): installation, file discovery, a verified change and saved reports.
- [Circuit-file workflow](docs/FILE-FIRST.md): inferred functions, native profiles and checked replacements.
- [Agent discovery loop](docs/AGENT-DISCOVERY.md): evidence-driven hypotheses, candidate evaluation and prebuild notes.
- [Adapter guide](docs/ADAPTER-GUIDE.md): bundles, frozen components, promised domains, config-only tasks, callbacks and evidence scope.
- [Structural research](docs/STRUCTURAL-RESEARCH.md): dependency-complete episodes and measured rounds.
- [Troubleshooting](docs/TROUBLESHOOTING.md), [first real targets](docs/FIRST-REAL-TARGETS.md), and [connected-agent trial](docs/CONNECTED-AGENT-TRIAL.md).
- [Agent skill](skills/ancillaq-research/SKILL.md): the repository's research workflow. It is not automatically installed globally.

## Circuit-file analysis and optimization

Use this workflow for a compiled artifact or to investigate the output of a generator. After installing AncillaQ as above, run:

```bash
.venv/bin/ancillaq inspect-file circuit.kmb --out work/inspection
.venv/bin/ancillaq discover circuit.kmb --out work/research
.venv/bin/ancillaq optimize circuit.kmb --out work/automatic --cost 'Q*(toffoli+t/4)'
.venv/bin/ancillaq restructure episode.kmb --out work/construct --rounds 2
.venv/bin/ancillaq search episode.kmb --out work/deep --clean-inputs 6,7,8,9 --cost 'Q*toffoli'
```

No adapter, project file or suggested replacement is needed for the file
workflow. Supported regions receive exact Boolean functions and sign-phase
analysis, including affine maps, bilinear accumulators and materialization
removal. Unsupported semantics stay opaque. `discover` supplies evidence to the
connected agent, which follows the skill to originate hypotheses and construct
candidates. A standalone CLI call does not invoke an AI provider.
In the v0.5 development tree, `search` proposes supported structural candidates
algorithmically without a supplied hypothesis. The example clean-wire IDs must
be replaced by the actual boundary promise; unspecified wires stay arbitrary.
For multi-output Boolean functions it can jointly change the input basis,
output basis and nonlinear factorization. The discovery receipt reports priced
and verified alternatives, their resource tradeoffs and, on small circuits,
how many different sets of nonlinear functions those alternatives compute.

## Earlier releases and capabilities

The 0.6 release candidate adds exact screening for partial Boolean tables, affine control fitting with counterexamples, repair-cost bounds and carrier-width certificates at named cuts. See the [finite table guide](docs/finite_tables.md) and [carrier guide](docs/carrier_screen.md). Combine edits with a shared parent using the [patch composition guide](docs/patch-composition.md).

**Contract-driven circuit restructuring on kickmix.** Version 0.5
adds automatic joint-function factorization, consumer-derived intermediate
values, input and output encodings, direct phase synthesis and reversible
storage/cleanup search. Read the [v0.5 design and acceptance gates](docs/V0.5-DISCOVERY.md)
and the [v0.5.2 release](https://github.com/almond-lab/AncillaQ/releases/tag/v0.5.2).
Search also supports [declared input domains](docs/PROMISED-DOMAINS.md) and
[exact fractional phase endpoints](docs/FRACTIONAL-OBSERVABLES.md). AncillaQ 0.4 added an experiment
workflow for existing scripts, sweeps, shared job ownership and structured agent
feedback. Its circuit layer recovers bounded
semantic functions and effects, constructs candidates through generic mechanisms,
and retains checked alternatives and reusable transformations. The connected agent
uses its evidence to propose further structural changes. Automatic understanding of a
supplied circuit is a required core capability; broad arithmetic-stage recovery
and the historical discovery benchmarks remain incomplete.

The [product specification](docs/SPECIFICATION.md) is preserved verbatim.
The [acceptance ledger](docs/ACCEPTANCE.md) separates implemented APIs from
unmet research milestones. See [v0.4.2 fixes](docs/POST-0.4.1-FIXES.md),
[v0.4.1 fixes](docs/V0.4.1-FIXES.md),
[v0.3.1 fixes](docs/V0.3.1-FIXES.md),
[v0.3 issue coverage](docs/V0.3-ISSUES.md) and
[release changes](CHANGELOG.md).

## What 0.4 adds

- Wrap existing scripts without a task adapter; retain declared inputs, outputs,
  settings, metrics, logs and independent verification receipts.
- Run bounded sweeps with explicit seeds, shared resource claims, event cursors,
  owned cancellation and checkpoint/stage-lineage resume.
- Use calibrated cheap tests and held-out continuation policies to prioritize
  compute, preserving risk labels, audited misses and resumable checkpoints.
- Give the connected agent a retained research packet and record its next
  decisive experiment; compare only compatible independently verified costs.

The execution backend is single-host Linux with offline bubblewrap and cooperative
aggregate reservations. Hard aggregate quotas and a remote cluster scheduler are
not implemented. A verified fixture workflow does not establish a new contest
optimization or completion of the open circuit-lifting research milestones.

## What 0.3 adds

- Numeric artifacts as research objects: hashed named arrays, explicit units and
  trainable masks, lineage, pinned/calibrated scorers and priced stage pipelines.
- Error-budget attribution, discrete shape pricing, compatible experiment transfer,
  convergence bands, scoped quadratic rounding floors and sensitivity maps.
- Checkpoint/resume jobs with predeclared observed stop rules, bounded offline
  workers, safe-portfolio/bet comparisons and independent verification on readiness.
- Exact bounded Boolean effects for CSWAP, classical controls, HMR outcome
  variables, conditional phase repairs and resets with proved or declared clean inputs.
- Interior-window and finite-promised-domain queries with explicit scope and
  hashes; constructive reversible compression witnesses and phase-only synthesis.
- Generic constructor registry, complete-boundary candidate checks, retained
  nonwinning intermediate representations, Pareto records, and learned native
  transformations whose preconditions and equivalence are checked on reuse.
- Bilinear tensor extraction, flattening and certified slice-substitution bounds,
  bounded decomposition search and reversible lowering. These rank bounds have
  an explicit bilinear model; they are not unrestricted quantum resource floors.
- Disk-backed repeated-kernel indexing, bounded Python windows, progress output
  and range scans. The SDK still loads one native circuit and spools canonical text.
- Binary bundle circuits, preserved virtual environments, configurable sandbox
  budgets, retained rejected receipts and count-aware probability objectives.

The [500,000-line synthetic benchmark](docs/V0.3-STREAMING-BENCHMARK.json)
took 20.8 seconds with approximately 63 MB process peak RSS in the release
environment. Different semantics, unique kernels, term budgets and native input
sizes change runtime and memory; a full 50-million-instruction host circuit was
not benchmarked for this release.

The separate [native candidate benchmark](docs/V0.3-NATIVE-CANDIDATE-BENCHMARK.json)
actually built and simulated **1,000,000 distinct small circuits in 595.85 seconds**,
checking all 256 input assignments per candidate. The [guided search comparison](docs/V0.3-CANDIDATE-BENCHMARK.md)
shows how recovered tensor constraints avoid most invalid proposals. This is
bounded component search, not million-candidate throughput for full host circuits.

## Included from 0.2

- Task-specific frontends, multi-file bundles, numeric data and frozen opaque
  components through the ordinary Line/build/verify/replay pipeline.
- Configuration-only artifact tasks with pinned external verifier commands, plus
  typed pinned callbacks for trusted Python integrations.
- Explicit promised-input domains, checked zero resets, cached native instruction
  segments and batched finite-domain simulation.
- Proved affine HMR branch reduction where applicable, with honest executed and
  represented counts; unsupported dependencies use full enumeration or refuse
  the budget. Deterministic shards remain partial evidence.
- Scoped Boolean dependency and information-slack queries, counting bounds and
  bounded exact XOR/AND minima. These do not imply free scratch or a full quantum
  resource lower bound.
- Source-less region receipts bind recovered exact Boolean/sign-phase maps to
  source bytes and contracts, with explicit same-backend symbolic replay.
  Unsupported regions remain unknown; no scale model is invented.
- Precommitted probability-policy comparisons with failure budgets and per-draw
  objectives; candidate-selected favorable draws are rejected.
- A JSONL reversible-operation frontend sharing the native kickmix execution
  backend, alongside native circuit input.
- Stable integer-key record serialization, artifact-checked negative evidence,
  JSONL/CSV/JSON history import and scoped memory application on a new base.
- Store-only JSON/Markdown research reports covering Lines, outcomes, mechanisms,
  measured deltas, file attempts, prebuild notes, reopening conditions, shared
  failures and stored gap snapshots. Missing gaps stay unknown; reporting runs
  no generators or verifiers.

The core still provides content-addressed artifacts, semantic contracts,
phase debts, scoped patches, measured prices, independent verification gates,
replay quarantine and compatibility-checked composition. See the acceptance
ledger for the scope of each implementation and remaining research milestones.

## Original structural example

```bash
.venv/bin/ancillaq --project examples/and_fusion/ancillaq.toml init
.venv/bin/ancillaq --project examples/and_fusion/ancillaq.toml analyze and
.venv/bin/ancillaq --project examples/and_fusion/ancillaq.toml gaps and
```

```python
import ancillaq

p = ancillaq.open('examples/and_fusion/ancillaq.toml')
p.init()
base = p.task('and').base_design()
line = p.open_line(base, 'fuse', ['lane-0', 'lane-1', 'lane-2'],
                   implementation={'fused': True},
                   note='Consume products directly and remove intermediate scratch')
assert line.lab(bits=2).passed
price = line.build()
design = line.verify()
assert p.replay(design.id)['passed']
```

The fixture implements `y ^= a & b`, preserving arbitrary initial accumulators.
It changes **12Q / 6 Toffolis to 9Q / 3 Toffolis**, reducing `Q × Toffolis` from
**72 to 27**. Its explicitly labeled demo verifier checks all 512 full-size
inputs. This is a teaching fixture, not a competitive result. File-mode
replacement equivalence likewise does not establish the supplied base's contest
eligibility.

## Evidence and compatibility

Python adapters/callbacks are trusted code. External commands use the offline
Bubblewrap runner with no unsafe fallback. Certificates bind evidence to
artifacts and task configuration; they are reproducibility records, not signed
attestations or general mathematical proofs. Approximate numerical acceptance
requires the task's actual independent checks.

String-key record hashes retain their encoding. Integer dictionary keys now
normalize recursively to strings before sorting/hashing; mixed key types are
rejected to prevent collisions. Existing saved records are not rewritten.
Strong negative labels require valid stored blob evidence, and old unsupported
claims are downgraded when memory/report APIs read them. See
[compatibility notes](CHANGELOG.md#compatibility-and-evidence-changes).

A fresh untagged eight-bit fixture also produces two automatic rewrites without
an adapter or supplied hypotheses: static cost 32→16, exact independent checking
of 256 arbitrary dirty inputs, and replay. This is a bounded original fixture,
not historical or competition acceptance.

The ≥90% structural typing / ≥95% boundary-agreement benchmark, historical
3-of-4 restructure discovery and R1–R6 replay targets have not been established.
The actual 322-attempt historical ledger was not found. Real import checks cover
16 workflow attempts, 87 CSV entries, one wrapped research note and a separate
262-row event log; event rows are not counted as historical attempts.

## Storage and publication

Each project or discovery output owns its `.ancillaq` store. Old designs and losing
siblings remain. Private circuits, source snapshots, competition arrays and
credentials do not belong in this repository. AncillaQ contains no automatic
competition submission command.

## License

Licensed under the [Apache License 2.0](LICENSE). Developed by [Almond Quantum](https://almond.org); third-party dependencies retain their own licenses.
