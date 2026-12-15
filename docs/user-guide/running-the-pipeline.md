# Running the pipeline

`simace run` reads the scenario files in `config/` and writes under
`results/` and `logs/`. Run it from anywhere inside the repository: the
commands find the directory that holds `config/_default.yaml` by walking up
from the current directory. `--config-dir`, `--results` and `--logs` point
them elsewhere.

## Run scenarios

```bash
pixi run simace run baseline10K            # one scenario
pixi run simace run base                   # every scenario in config/base.yaml
pixi run simace run base dev --jobs 6      # two folders, six replicates at a time
```

Each target is a scenario name, or else a folder name, which stands for
every scenario whose `folder` it is. A
scenario named more than once runs once. `simace run` computes every
replicate of every target through one pool of `--jobs` workers, then draws
each scenario's plots and HTML atlas. Each replicate goes through three
stages in this order: simulate, cohort, analyze. Each stage reads the files
the previous one wrote. The `cohort` stage runs phenotype, censoring, and
ascertainment in one process and writes only `cohort.parquet` and
`phenotyped_population.yaml`, so no intermediate trait file is written
([ADR 0021](../adr/0021-two-canonical-replicate-parquets.md)).

| Flag | Effect |
|---|---|
| `--rep 2 5-8` | Compute only these replicates, given as numbers or inclusive ranges. Needs exactly one scenario |
| `--jobs 3` | Compute three replicates at once, across every target. Each stage process is limited to one thread, except that pedigree-graph's relationship-pair extraction gets a third of the cores |
| `--dry-run` | Print the exact stage commands and write nothing |
| `--force` | Recompute the requested replicates even when they are complete |
| `--fail-fast` | Stop starting new replicates after the first failure |
| `--no-plots` | Skip the plots and atlas |
| `--until cohort` | Stop each replicate after this stage (`simulate`, `cohort`, or the default `analyze`). The replicate is `partial`, and a later run without `--until` resumes it at the next stage. Skips the plots |
| `--max-memory 8G` | Kill any stage whose memory, over the stage process and its worker processes, goes over 8 GiB, which fails its replicate. In a delegated cgroup (see [Stage timing](output-structure.md#stage-timing)) this is the kernel limit `memory.max` with swap off. Page cache counts toward it and is reclaimed before the kernel kills the stage, so a stage near the cap slows down before it dies. Without one, `simace run` polls the summed resident memory from `/proc` every 0.1 s; off Linux it refuses `--max-memory`. The cap is per stage, so `--jobs 3` can use up to three times it |
| `--format pdf` | Also write `plots/atlas.pdf`; `plots/atlas.html` is always built |
| `--results DIR`, `--logs DIR`, `--config-dir DIR` | Use other roots than `results/`, `logs/`, `config/` |

## Preview the run

To see the commands without running them, add `--dry-run`:

```bash
pixi run simace run baseline10K --dry-run
```

Before a run that takes more than a few minutes, preview it, and check what
its stages needed last time:

```bash
pixi run simace show baseline10K
```

`simace show` prints the scenario's resolved parameters, per-replicate seeds
and paths, and a `timing` block with, per stage over the complete
replicates, the median wall time, and the largest `max_rss_mb` and
`tree_peak_mb` with the replicate that set each. Size `--jobs` and
`--max-memory` from `tree_peak_mb`, which covers worker processes.

## Summarize a folder

```bash
pixi run simace gather base
```

`simace gather` reads the `report.yaml` of every complete replicate of every
scenario that `config/base.yaml` lists, writes `results/base/report_summary.tsv`,
and draws the validation plots and atlas in `results/base/plots/`. Pass
`--format pdf` to write the PDF atlas beside the HTML one.

It prints one line per scenario with how many replicates it included
(`base/baseline10K: 2 of 3 reps`) and one line per replicate it left out,
with the state: `absent`, `incomplete` with the missing or rewritten files,
or `stale` with the changed keys. Replicate directories beyond the configured
`replicates`, and scenario directories the config no longer lists, are named
and left out.

For a folder the config no longer describes, pass `--all`. It then gathers
every replicate directory on disk that has a `run.yaml` and a `report.yaml`,
still checking a replicate against the config when the config lists its
scenario.

## Run on-demand checks

```bash
pixi run simace validate base --jobs 8
pixi run simace gather base  # copies the verdicts into verdicts.tsv
```

`simace run` runs only Analyze's quality checks, whose failure means the
replicate is wrong. `simace validate` runs the calibrated tests: checks with a
designed false-positive rate, so one replicate's result is one draw and the
verdict is decided across replicates
([ADR 0028](../adr/0028-analyze-validate-boundary.md)). Today they are onset τ
for frailty traits ([Methods, Onset τ](../concepts/methods.md#onset-τ)), which
regenerates the phenotyped population's raw onsets from the replicate's seed,
the sibling inheritance tests `mendelian_residual` and `household_draw`
([Methods, Sibling inheritance](../concepts/methods.md#sibling-inheritance)),
the recorded generation 0 tests `total_variance` and `cross_trait_rC`
([Methods, Recorded generation 0](../concepts/methods.md#recorded-generation-0)),
and `mate_correlation`, the mate correlations per parents' generation
([Methods, Mate correlation](../concepts/methods.md#mate-correlation)),
which read the recorded pedigree and the parameters in `report.yaml`, and
`tetrachoric_se`, which reads the pairwise tetrachoric correlations and
their SEs from `report.yaml`
([Methods, Tetrachoric SE](../concepts/methods.md#tetrachoric-se)).

It works on complete replicates only, skipping the others with their state,
and writes each replicate's `validation.yaml`. A replicate whose
`validation.yaml` already holds the requested checks from the same build (the
simace version and `git describe`, ignoring `-dirty`) is not validated again;
`--force` validates it anyway, which you need after changing code without
committing. `--rep` limits the replicates of one scenario, `--checks` the
check families, and `--dry-run` prints the per-replicate commands and the plot
commands of each scenario whose replicates are all complete, current or not.
Like `simace run` it takes each scenario's lock, and a later recompute of a
replicate removes its `validation.yaml` and both verdicts.

It prints one line per replicate (the cells scored and the largest |z|, never
a pass), then each scenario's verdict, and the folder's for a folder target:

```text
[onset_tau_weibull] verdict pass: 27 test(s) at alpha 1.85e-03 each, familywise 0.05 over 100 rep(s); results/onset_tau/onset_tau_weibull/validation_summary.yaml
[onset_tau] folder verdict pass: 161 test(s) at alpha 3.11e-04 each, familywise 0.05 over 500 rep(s); results/onset_tau/validation_summary.yaml
```

A verdict is `pass`, `fail`, or `insufficient`. Each family holds every test
at a familywise 5%. A test with fewer replicates than it needs, 20 for each
test today, is `insufficient`, never pass. Each verdict is written to
`validation_summary.yaml`
([Output structure](output-structure.md#validation_summaryyaml)). A scenario
gets one only when every complete replicate was validated with every test by
one build, and a folder only when it is the target and every scenario has
one; otherwise the command prints `no verdict` and why. Cite the folder's
verdict: it also pools each test across scenarios, which needs their rep seed
ranges not to overlap.

Then it rebuilds the plots and atlas of each scenario whose replicates are all
complete and whose plots no longer show the current verdict; the onset-τ page
and the calibrated-tests page show it. `--no-plots` skips this. `simace gather` copies the verdicts into
`results/{folder}/verdicts.tsv` and draws the folder's verdict as the first
page of the validation atlas; it decides nothing. When a verdict changes after
a gather, `simace validate` says to rerun `simace gather`.

| Exit code | When |
|---|---|
| 0 | No target's own verdict is `fail`, including `insufficient` and no verdict |
| 1 | A replicate's command errored (its log is under `logs/`), a plot rebuild failed, or another run holds a scenario's lock. Takes precedence over 3 |
| 2 | A bad target or option |
| 3 | A target's own verdict is `fail`: the folder verdict for a folder target, the scenario verdict for a scenario target |

A scenario's `fail` inside a folder target is printed but does not set the
exit code. Each scenario family is at a familywise 5%, so five of them would
fail a correct folder about 23% of the time. To fail on a scenario, name it
as a target. Replicates are seeded, so a `fail` repeats until the code or the
seeds change.

The per-replicate command takes explicit files and flags, like the stage
subcommands: `simace validate --pedigree … --report … --seed … --checks
onset_tau … --output …` plus the phenotype flags of `simace cohort`. Analyze's quality
checks are not part of `simace validate`; `simace analyze` runs them.

## Rerun and resume

`simace run` writes a replicate's `run.yaml` only after every stage of the
replicate succeeds. It records the scenario, replicate number, seed, and
parameters the replicate was computed from, and the size and modification
time of every output file. A replicate is complete when its `run.yaml`
matches the current config and every output file of the replicate exists
as recorded.

When you rerun a scenario, each requested replicate is handled as a whole:

| State | What `simace run` does |
|---|---|
| Complete | Skips the replicate |
| No `run.yaml`, for example after an interruption | Recomputes the replicate from the first stage |
| Built through an earlier stage with `--until` (`partial`) | Resumes at the first missing stage, keeping the earlier outputs, and rewrites `params.yaml` from the current config. Only the keys of the stages already run can make it stale |
| `run.yaml` matches, but an output file is missing or was rewritten after `run.yaml` (`incomplete`) | Recomputes the replicate from the first stage and names the files |
| `run.yaml` differs from the current config, or belongs to another replicate (`stale`) | Refuses and names each differing key with its recorded and current value (`N: 999 -> 300`). `--force` recomputes |

After the replicates, `simace run` prints one summary line per scenario with
the counts (`summary: 2 skipped, 3 computed, 1 failed`), then one line per
failed replicate naming the stage and its log, and one per refused replicate
naming the changed keys. With several scenarios a `[total]` line follows.

Plots and the atlas are rebuilt on every run for each scenario whose
replicates are all complete. After changing a plotting module, rerun the
scenario: complete replicates are skipped and only the plots are redrawn.
`--no-plots` skips them.

A successful plot pass writes `plots/plots.yaml`, recording which
replicates' `run.yaml` files the plots were built from and the atlas files
it wrote. The run ends with one `plots:` line per scenario, and `simace ls`
shows the same: `current`, `absent`, or `stale` with the reason (a replicate
recomputed since or not plotted, a replicate no longer complete, or an atlas
file missing). A run with `--no-plots`, or of a subset of replicates while
others are incomplete, exits 0 with the replicates it computed and leaves
the plots stale or absent; the line says so.

A replicate computed before the two-file results layout
([ADR 0021](../adr/0021-two-canonical-replicate-parquets.md)) is stale: its
`run.yaml` lists the old stages and has no `layout`, so the reason reads
`layout: (absent) -> 2`. `--force` recomputes it and deletes the files only
the old layout wrote: `pedigree.full.parquet`, `trait.parquet`,
`trait.raw.parquet`, and `trait.full.parquet`.

A code change does not make a replicate stale. `run.yaml` records the simace
version and, in a git checkout, the commit (`git describe --tags --always
--dirty`) that built the replicate, and `simace ls` shows either when it
differs from what you are running. After a fix that changes results, rerun
the affected scenarios with `--force`.

`run.yaml` also records, under `platforms`, the platform each stage ran on:
the operating system, CPU architecture, Python, the versions of the numeric
packages, and the BLAS library with the kernel it selected for that CPU. Each
stage's process writes its own record, and the list groups the stages by
record, so a replicate computed in one environment has one entry:

```yaml
platforms:
- stages:
  - simulate
  - cohort
  - analyze
  platform:
    system: Linux
    machine: aarch64
    python: 3.15.2
    packages:
      numpy: 2.5.5
      scipy: 1.18.1
      # numba, polars, pedigree-graph, pg-phenotype
    blas:
    - internal_api: openblas
      version: 0.3.34
      architecture: neoversen1
```

A replicate resumed on another host gets a second entry naming the stages
that ran there, and `simace ls` notes it (`stages ran on 2 platforms`). A
stage with no record, such as one kept from a `run.yaml` written before the
list existed, is listed with `platform: null`. The record is never compared.
A seed is deterministic in one environment. Across platforms the pedigree is
expected to agree but is not guaranteed to, and the last bits of float64
values follow the BLAS kernel
([ADR 0035](../adr/0035-supported-platforms-and-reproducibility.md)).

To see the state of every replicate, run `simace ls`:

```bash
pixi run simace ls base
```

Each scenario prints one line with the count of replicates in each state,
then the state of its plots. Complete replicates are counted only; every
other replicate is listed with the reason, grouped by state:

```
base/baseline10K  5 reps: 3 complete, 1 stale (rep2: N: 999 -> 10000), 1 absent (rep5); plots absent
base/baseline100K  3 reps: 3 complete (reps 1-3: built at v2026.9-3-gabc123); plots stale (rep3 recomputed since)
base/baseline1M  3 reps: 3 complete; plots current
```

In an editable checkout the version is the one from the last
`pixi install`, so commits since then show up in the `built at` note, not
the version.

Only one `simace run` of a scenario can run at a time. The run holds a lock on
`results/{folder}/{scenario}/.run.lock`; a run that names several scenarios
takes every lock before starting, and a second run of a locked scenario
exits naming the lock and the first run's pid. To compute several replicates
at once, pass `--jobs` to one run instead of starting several. Runs of
different scenarios do not block each other, and `--dry-run` does not take
the lock. If the run process is killed, the lock stays held until its active
stage processes exit, so the pid in the message may be gone while a stage it
started still holds the lock.

## Run one stage by hand

Every stage is also a subcommand that takes explicit input and output paths
and one flag per parameter. It never reads `config/`. To see a stage's flags,
pass `--help`:

```bash
pixi run simace simulate --help
```

The commands `simace run --dry-run` prints are valid stage invocations, so
you can copy one and rerun a single stage while debugging. Each stage's log is
in `logs/{folder}/{scenario}/rep{N}/{stage}.log`, and its wall time and peak
memory are in `results/{folder}/{scenario}/rep{N}/timing.tsv`.

A stage rerun this way rewrites its output, which no longer matches the size
and time recorded in the replicate's `run.yaml`. `simace ls` then shows the
replicate as incomplete (`rep2: cohort.parquet changed`), `simace gather`
leaves it out, and the next `simace run` recomputes it from the first stage.
To keep a debugging output out of the results, point the stage's output
flags at another directory.

The recorded size and modification time also mean a copy of a results tree
must preserve modification times (`cp -a`, `rsync -a`), or every replicate in
the copy reads as incomplete and the next `simace run` recomputes it.

`simace phenotype`, `simace censor`, and `simace ascertain` run the three
phases of the `cohort` stage one at a time, reading and writing trait files
at the paths you give. `simace run` does not call them. `simace phenotype` takes the same
phenotype flags as `cohort`: each trait's model parameters go in
`--phenotype-params{N}` as a YAML flow mapping, such as
`--phenotype-params1 '{distribution: weibull, scale: 316.228, rho: 2.0}'`.

`simace validate` and `simace effective-size` are not part of
`simace run`. `effective-size` takes the replicate's `pedigree.parquet` as
`--pedigree` and its `cohort.parquet` as `--cohort`, beside its
`params.yaml`, and estimates Ne on the analysis pedigree it rebuilds from
them.

## Convert parquet to TSV

To read a parquet file in R or a spreadsheet, convert it with
`simace parquet-to-tsv`. It writes a `.tsv.gz` file next to each parquet file.

```bash
pixi run simace parquet-to-tsv results/base/baseline10K/rep1/pedigree.parquet
pixi run simace parquet-to-tsv results/base/baseline10K/rep1/*.parquet
```

For an uncompressed `.tsv`, pass `--no-gzip`. To write eight decimal places
instead of the default four, pass `-p 8`.

## Export to PLINK

To read a replicate's pedigree in PLINK, GCTA or another tool that takes a
`.fam` file, export it with `simace export-plink`:

```bash
pixi run simace export-plink \
    --pedigree results/base/baseline10K/rep1/pedigree.parquet \
    --cohort results/base/baseline10K/rep1/cohort.parquet \
    -o results/base/baseline10K/rep1/plink/rep1
```

This writes three files:

- `rep1.fam`: `FID IID PAT MAT SEX PHENO`, tab-separated, no header. PHENO is
  trait 1.
- `rep1.pheno`: `FID IID affected1 affected2`, with a header, for PLINK's
  `--pheno`.
- `rep1.twins`: one line per MZ pair, `IID1 IID2`, with a header. PLINK has
  no twin field.

With `--cohort`, the files hold the analysis pedigree: the people `simace run`
analyzed, plus their ancestors. Without it, they hold the whole recorded
pedigree and every phenotype is `-9`. `-o` is a stem: the command appends the
extensions and refuses a stem that already ends in one.

Every person has FID `1`, because PLINK links a child only to parents with the
same FID. The IID is `id_<id>`, where `<id>` is the simACE id, and a missing
parent is `0`. Sex is `1` for male and `2` for female. Case status is `2` for
a case, `1` for a control, and `-9` for anyone outside the analysis sample:
the sample's ancestors, including those phenotyped but not drawn.

## Troubleshooting

| Error | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'simace'` | Run the command through `pixi run` |
| `FileNotFoundError: config/_default.yaml` | Run the command from inside the repository, or pass `--config-dir` |
| `refused: run.yaml differs in ...` | The scenario changed after that replicate ran. Rerun with `--force` |
| `simace run: ... is locked (...) by simace run pid ..., or by a stage it started` | Wait for that run to finish. The lock is released when its last process exits, even if the run was killed |
| `simace run: unknown target ...` | Neither a scenario nor a folder in `config/`; the message lists both |
| A stage failed | Read the log the summary names, in `logs/{folder}/{scenario}/rep{N}/` |
| A large-N simulation is killed or hangs | Check `simace show` for the peak memory of past replicates, lower `--jobs` so fewer replicates share memory, or pass `--max-memory` so an oversized stage fails with a clear error instead of pushing the machine into swap |
| `FAILED (exit -9, killed for going over --max-memory)` | The stage needed more than the cap. Raise `--max-memory` or lower `N` |
