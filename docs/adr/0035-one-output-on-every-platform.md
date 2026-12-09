# ADR 0035: A seed gives one simulation output on every platform

## Status

Proposed 2026-12-09; implemented on the branch `multi-platform-reproducibility`.
Amends [ADR 0018](0018-retire-conda-family-environment.md): its decision 1
(the pipeline is Linux-only) and its rejection of platform-conditional
dependencies. The rest of ADR 0018 stands.

## Context

ADR 0018 made the pipeline Linux-only for two reasons: the manifest pinned
`mkl`, which has no ARM build, and there was no Mac to test on. Neither holds
now. Development moved to an Apple Silicon machine, and nothing in simace
imports MKL.

The move also showed that the digests in
`tests/simulation/test_simulate_golden.py` held on one machine only. Measured
on `dev` at `53c3dc4`, one lock and one seed, on 2026-12-09:

- **Three x86-64 hosts gave three digests per config.** The digest followed
  the kernel OpenBLAS selected for the CPU: Haswell on the machine that
  recorded the digests, Cooperlake on a GenomeDK node (AMD EPYC 9654), Nehalem
  under Rosetta. Only the float64 `liability{t}` columns differed, by at most
  8.9e-16. Every integer column and every float32 column (A, C, E are stored
  float32, ADR 0015) was the same byte for byte.
- **Pinning the kernel is not an option.** `OPENBLAS_CORETYPE=HASWELL`
  reproduced the recorded digests on all three hosts and segfaulted a
  512 x 512 matrix product (`simace/analysis/stats/onset_tau.py`) on the
  AVX-512 node, in every run.
- **On ARM64 the three assortative configs produced a different pedigree**
  (other fathers), the same on Linux and macOS. Two causes:
    1. `_metropolis_full` and `_metropolis_single` compiled with
       `fastmath=True`, which lets the compiler reorder the sums an accept or
       reject compares.
    2. Single-trait pairing sorted with NumPy's default sort. A mating slot
       repeats an individual, so slot liabilities tie exactly, and the default
       sort orders ties as its implementation happens to, which differs
       between the x86 and ARM builds.

## Decision

1. **A seed gives one pedigree on every supported platform.** The supported
   platforms are `linux-64`, `linux-aarch64`, and `osx-arm64`. Every integer
   column and every float32 column of simulation output is the same byte for
   byte on all three. A float64 column agrees to rounding: its last bits
   follow the BLAS kernel.
2. **A kernel that makes a discrete decision compiles without `fastmath`, and
   a sort that can see tied keys is stable.** In mating that is the two
   Metropolis kernels, `_fast_rank`, the slot-score orders, and the copula
   ranks (`kind="stable"`).
3. **The golden test pins the exact columns with one digest per config.**
   There is no per-platform table. Each `liability{t}` column is checked
   against the sum of its stored float32 components to 1e-6 (the largest
   deviation measured is 1.4e-7). A new float64 column fails the test until it
   is pinned by value.
4. **One lock covers the three platforms.** `pixi.toml` lists them, and `mkl`
   moves to `[target.linux-64.dependencies]`.
5. **CI runs the suite on the three platforms**
   (`.github/workflows/test.yml`). It is the standing check of decision 1.
6. **`run.yaml` records the platform that computed a replicate**: operating
   system, CPU architecture, Python, the versions of the numeric packages,
   and the BLAS library with the kernel it selected. Informative only; it
   never makes a replicate stale.
7. **Linux-only mechanisms stay Linux-only.** `--max-memory` (cgroups and
   procfs), `tools/host_check.py`, and the benchmark process sampler are not
   ported. Their tests carry `tests.conftest.linux_only`.

## Considered Options

- **Pin the OpenBLAS kernel** (`OPENBLAS_CORETYPE`). Rejected: it crashes on
  AVX-512 hosts, has no ARM equivalent, and ties every user to one CPU
  generation's code path.
- **A digest table per platform.** Rejected: it would have recorded the
  divergence instead of removing it. With the two causes fixed, one table
  holds everywhere.
- **Statistical equivalence only across architectures.** Rejected: exact
  equality turned out to be attainable, and it is worth more. A config and a
  seed quoted in a paper reproduce the same pedigree on a laptop and on a
  cluster.
- **Store liability as float32.** Rejected for now: it changes the output
  schema for every consumer, and the column is derived from stored
  components.
- **Stay `linux-64` only and emulate on ARM hosts.** Rejected: under Rosetta
  the suite ran 2.4x slower than natively (80 s against 34 s), numba
  compilation about 10x slower, and Apple Silicon users would still have no
  environment.

## Consequences

- **The golden digests changed, and so did some x86 output.** Stable sorts
  reorder tied slots, so on x86 the single-trait and per-generation
  assortment configs now give a different pedigree than before this ADR. The
  Wright-Fisher, no-assortment, and two-trait configs give the same integer
  and float32 columns as before. A result computed earlier with single-trait
  assortment is not reproduced by its seed.
- **Where the one-output claim was checked.** The five golden digests agree
  on macOS ARM64, Linux ARM64, x86-64 under Rosetta (Nehalem kernel), and
  x86-64 on GenomeDK (Zen kernel). At N = 50,000 the five configs agree
  between x86-64 and ARM64. The three scenarios of `config/test.yaml`, run
  through analyze on x86-64 and ARM64, agree in all 260 parquet columns
  except `liability{t}` in one scenario, by at most 1.1e-15.
- **The suite passes on four hosts** with this branch's lock: Linux x86-64
  on GenomeDK (2438 passed), x86-64 under Rosetta and Linux ARM64 (2497
  passed each), and macOS ARM64 (2429 passed). The counts differ by the
  Linux-only tests and by how many nested checkouts the pixi-pin test finds.
- **What no test covers yet.** Only simulation output is pinned by a test.
  The later stages matched in the check above, but nothing fails if one
  drifts, and the YAML reports were not compared.
- **Cost.** `run_simulation` at N = 50,000, best of five: single-trait
  assortment 8% slower on ARM64 (0.092 s to 0.099 s); the other configs and
  all of x86-64 within the run-to-run spread.
- **macOS runs the pipeline without `--max-memory`**, which already refuses
  to start off Linux. Six tests of Linux-only mechanisms are skipped there,
  beside the nine cgroup tests that skip wherever no cgroup is delegated.
- **Plots below 72 dpi fail on macOS.** The plot style asks for Helvetica
  first; macOS resolves it to the system `Helvetica.ttc`, which matplotlib
  cannot render at 50 dpi. The default of 150 dpi is unaffected. The style
  is unchanged; `test_custom_dpi` now uses 75 dpi.
- **The family manifests are unchanged.** fitACE, pedigree-graph, pedsum, and
  pg-phenotype still lock `linux-64` only.
- **The launcher tolerates a process that exits during a procfs read.** The
  read raises `ProcessLookupError`, not `FileNotFoundError`; the `/proc`
  poller hit it once in six runs on GenomeDK.
