# ADR 0035: Three supported platforms, and what a seed promises across them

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
  (other fathers). Two causes were found and removed:
    1. `_metropolis_full` and `_metropolis_single` compiled with
       `fastmath=True`, which lets the compiler reorder the sums an accept or
       reject compares.
    2. Single-trait pairing sorted with NumPy's default sort. A mating slot
       repeats an individual, so slot liabilities tie exactly, and the default
       sort orders ties as its implementation happens to, which differs
       between the x86 and ARM builds.
- **One difference remains.** At N = 50,000 single-trait assortment gives a
  different pedigree on macOS than on Linux: dedup picks a swap partner with
  a k-d tree query, and which of several equally near rows it returns
  differs between the two builds
  ([#103](https://github.com/rwaples/simACE/issues/103)).

tskit and msprime, which face the same question, promise a deterministic
result for a seed without stating a scope across platforms, record the
operating system, machine and library versions in every output's provenance,
and say that exact reproduction can fail "due to missing files, issues with
numerical precision and so on". This ADR takes the same position.

## Decision

1. **Three platforms are supported: `linux-64`, `linux-aarch64`, and
   `osx-arm64`**, for the pipeline and for the library. `linux-64` is the
   reference: it is what the cluster and CI's first job run. One lock covers
   the three; `mkl` moves to `[target.linux-64.dependencies]`.
2. **A seed is deterministic in one environment.** The same lock, platform
   and BLAS kernel give the same output. Across platforms the integer and
   float32 columns of simulation output are expected to agree, and do in
   every case tested except #103, but that is not guaranteed. A float64
   column agrees to rounding only: its last bits follow the BLAS kernel.
3. **`run.yaml` records the environment** under `platform`: operating system,
   CPU architecture, Python, the versions of the numeric packages, and the
   BLAS library with the kernel it selected. A resume on another host keeps
   the earlier record under `earlier_platforms`. Informative only: it never
   makes a replicate stale, and it is best effort, so it can never cost a
   finished replicate its manifest. It describes the `simace run` launcher;
   recording each stage's own platform is
   [#104](https://github.com/rwaples/simACE/issues/104).
4. **Avoidable divergence is removed where it is found.** A kernel that makes
   a discrete decision compiles without `fastmath`, and a sort that can see
   tied keys is stable. In mating that is the two Metropolis kernels,
   `_fast_rank`, the slot-score orders, and the copula ranks.
5. **The golden test is a refactoring guard, not the cross-platform
   contract.** It pins the integer and float32 columns with one digest per
   config, which holds on all three platforms at its size (N = 200). Each
   `liability{t}` is checked against the sum of its stored float32
   components to 1e-6, and its sum and sum of squares are pinned to 1e-9,
   between the 1e-13 a BLAS kernel moves them and the 1e-6 a float32
   round-trip would. Correctness across platforms rests on the suite
   running on each platform and on the calibrated tests of `simace validate`.
6. **CI runs the suite on the three platforms, and the pip path on Linux and
   macOS** (`.github/workflows/test.yml`).
7. **Linux-only mechanisms stay Linux-only.** `--max-memory` (cgroups and
   procfs), `tools/host_check.py`, and the benchmark process sampler are not
   ported. Their tests carry `tests.conftest.linux_only`.

## Considered Options

- **Promise one output on every platform.** Rejected: it was this ADR's
  first draft, and #103 showed it false within a day. Tie order inside
  compiled libraries and the last bits of BLAS products are not ours to fix
  for good.
- **Pin the OpenBLAS kernel** (`OPENBLAS_CORETYPE`). Rejected: it crashes on
  AVX-512 hosts, has no ARM equivalent, and ties every user to one CPU
  generation's code path.
- **A digest table per platform.** Rejected: it would record divergence
  instead of removing the avoidable part of it.
- **Store liability as float32.** Rejected for now: it changes the output
  schema for every consumer, and the column is derived from stored
  components.
- **Linux only, with macOS reaching the library through pip alone.**
  Rejected: the maintainer develops on a Mac, and the pipeline already runs
  there once the Linux-only tests are marked.
- **Stay `linux-64` only and emulate on ARM hosts.** Rejected: under Rosetta
  the suite ran 2.4x slower than natively (80 s against 34 s) and numba
  compilation about 10x slower.

## Consequences

- **The golden digests changed, and so did some x86 output.** Stable sorts
  reorder tied slots, so on x86 the single-trait and per-generation
  assortment configs now give a different pedigree than before this ADR. The
  Wright-Fisher, no-assortment, and two-trait configs give the same integer
  and float32 columns as before. A result computed earlier with single-trait
  assortment is not reproduced by its seed.
- **What was checked.** The five golden digests agree on macOS ARM64, Linux
  ARM64, x86-64 under Rosetta (Nehalem kernel), and x86-64 on GenomeDK (Zen
  kernel). At N = 50,000 the five configs agree between Linux x86-64 and
  Linux ARM64; macOS differs from both in the single-trait config (#103). The
  three scenarios of `config/test.yaml`, run through analyze on Linux x86-64
  and ARM64, agree in all 260 parquet columns except `liability{t}` in one
  scenario, by at most 1.1e-15.
- **What no test covers.** Only simulation output at N = 200 is pinned. The
  later stages matched in the check above, but nothing fails if one drifts,
  and the YAML reports were not compared. #103 lists the other places where a
  tie or a reduction order could decide an outcome.
- **Cost.** `run_simulation` at N = 50,000, best of five: single-trait
  assortment 8% slower on ARM64 (0.092 s to 0.099 s); the other configs and
  all of x86-64 within the run-to-run spread.
- **macOS runs the pipeline without `--max-memory`**, which already refuses
  to start off Linux, and without the per-stage tree memory peak.
  `tools/host_check.py` says it is Linux-only and exits 3.
- **Plots on macOS use Arial ahead of Helvetica.** macOS resolves Helvetica
  to the system `Helvetica.ttc`, which matplotlib fails to render at 50 dpi
  and below.
- **fitACE's lock is regenerated; its pins do not move.** fitACE installs
  simace by path and its lock records simace's dependency list, which gained
  `threadpoolctl` and wider Python, polars and pyarrow ranges.
  `external/simACE-validate` installs simace the same way and needs the same
  after the merge. Every family manifest still locks `linux-64` only.
- **The launcher tolerates a process that exits during a procfs read.** The
  read raises `ProcessLookupError`, not `FileNotFoundError`; the `/proc`
  poller hit it once in six runs on GenomeDK.
