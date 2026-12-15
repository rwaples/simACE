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
- **On macOS, single-trait assortment at N = 50,000 produced a different
  pedigree than on Linux.** Dedup picks a swap partner with a k-d tree query.
  A woman's mating slots share one liability point, so several rows can be
  equally near, and which of them scipy returns differs between its macOS
  and Linux builds
  ([#103](https://github.com/rwaples/simACE/issues/103)). Dedup now takes
  the lowest of the tied rows.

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
   every case tested, but that is not guaranteed. A float64
   column agrees to rounding only: its last bits follow the BLAS kernel.
3. **`run.yaml` records the environment of each stage** under `platforms`:
   operating system, CPU architecture, Python, the versions of the numeric
   packages, and the BLAS library with the kernel it selected. Each stage's
   process writes its own record on the way out, to a file `simace run`
   names in its environment, because the float64 values follow the BLAS of
   the process that computed them and `simace run` itself loads only
   numpy's. The list groups the stages by record, so one environment is one
   entry and a resume on another host adds a second that names its stages
   ([#104](https://github.com/rwaples/simACE/issues/104)). A stage with no
   record is listed with `platform: null`. Informative only: it never makes
   a replicate stale, and it is best effort, so it can never cost a stage
   its exit status or a finished replicate its manifest.
4. **Avoidable divergence is removed where it is found.** A kernel that makes
   a discrete decision compiles without `fastmath`, a sort that can see
   tied keys is stable, and a library call that picks among ties gets a
   tie-break of ours. In mating that is the two Metropolis kernels,
   `_fast_rank`, the slot-score orders, the copula ranks, and dedup's
   nearest-row query (`_nearest_lowest_row`).
5. **The golden test is a refactoring guard, not the cross-platform
   contract.** It pins the integer and float32 columns with one digest per
   config, which holds on all three platforms: five configs at N = 200, where
   no dedup query ties, and one at N = 1000 where 8 of 10 do. Each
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
  first draft, and #103 showed it false within a day. That case is fixed,
  but tie order inside compiled libraries and the last bits of BLAS products
  are not ours to fix for good.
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
  assortment is not reproduced by its seed. The dedup tie-break changes a
  pedigree only where a dedup query tied, which none of the five N = 200
  configs does; their digests did not move with it.
- **What was checked.** The six golden digests agree on macOS ARM64, Linux
  ARM64, x86-64 under Rosetta (Nehalem kernel), and x86-64 on GenomeDK
  (Cooperlake kernel). Scaled to N = 50,000, the six configs agree on the
  same four hosts. The
  three scenarios of `config/test.yaml`, run through analyze on Linux x86-64
  and ARM64, agree in all 260 parquet columns except `liability{t}` in one
  scenario, by at most 1.1e-15.
- **What no test covers.** Only simulation output is pinned, at N = 200 and
  in one config at N = 1000. The later stages matched in the check above,
  but nothing fails if one drifts, and the YAML reports were not compared.
  #103 lists the other places that were checked for a tie or a reduction
  order deciding an outcome; the one left open by design is decision 2's
  float64 values, which feed ranks and the Metropolis tests.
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
  after the merge.
- **Six family manifests lock the three platforms; six stay `linux-64`
  only** (2026-12-15). pedigree-graph, pg-phenotype, pedsum, multimight,
  formal-validate and pg-phenotype-validate hold one lock for the three.
  Adding a platform to an existing lock leaves `linux-64` on its old pins
  and solves the new platforms fresh, which gave them a newer rust, ruff,
  pytest and numpy than `linux-64`; `pixi update` afterwards solves the
  three together, and that is how these six are locked. The other six each
  wait on a package with no build for a new platform: fitACE (`mkl`),
  simACE-validate (`slim`), pedigree-graph-validate (`r-genlib`),
  pedsum-validate (`r-pspline`) and nordic-geno-epimight (`r-jinjar`) on
  `linux-aarch64`, and poo-validate (`regenie`) on `osx-arm64`. These are
  the first package each solve stopped at, not a full list. On an ARM host
  they run through an x86-64 pixi. In the six that moved, the suites ran on
  `linux-aarch64` only: none was installed on `osx-arm64`, and none has CI
  on a platform other than `linux-64`.
- **The launcher tolerates a process that exits during a procfs read.** The
  read raises `ProcessLookupError`, not `FileNotFoundError`; the `/proc`
  poller hit it once in six runs on GenomeDK.
