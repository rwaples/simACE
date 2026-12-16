# Output structure

Every scenario writes under `results/{folder}/{scenario}/`. The placeholders
`{folder}`, `{scenario}`, and `{rep}` take the folder name, the scenario
name, and the replicate number, starting at 1.

```
results/{folder}/{scenario}/
├── rep1/
│   ├── params.yaml
│   ├── pedigree.parquet
│   ├── cohort.parquet
│   ├── phenotyped_population.yaml
│   ├── report.yaml
│   ├── plot_payload.yaml
│   ├── plotting_sample.parquet
│   ├── timing.tsv
│   ├── run.yaml
│   └── validation.yaml   (only after simace validate)
├── rep2/
├── rep3/
├── validation_summary.yaml   (only after simace validate)
└── plots/
    ├── *.png
    ├── atlas.html
    ├── atlas.pdf
    ├── plots.yaml
    └── timing.tsv
results/{folder}/
├── report_summary.tsv
├── validation_summary.yaml   (only after simace validate on the folder)
├── verdicts.tsv              (simace gather)
└── plots/
    ├── *.png
    ├── atlas.html
    └── atlas.pdf
```

A replicate directory also holds per-method subdirectories and files that
fitACE writes, such as `epimight/`. This page lists the simACE outputs only.

## Per-replicate files

| File | Written by | Description |
|---|---|---|
| `params.yaml` | `simace run` (`simace/simulation/emit_params.py`) | The resolved simulation parameters for this replicate |
| `pedigree.parquet` | `simace/simulation/simulate.py` | The recorded pedigree after burn-in, with every recorded link. Ascertainment never rewrites it |
| `cohort.parquet` | `simace/cli/cohort_stage.py` | One row per member of the analysis pedigree, with censored outcomes set for the analysis sample and null for the other members. This and `pedigree.parquet` are what fitACE reads. See [Ascertainment, Who is in `cohort.parquet`](ascertainment.md#who-is-in-cohortparquet) |
| `phenotyped_population.yaml` | `simace/cli/cohort_stage.py` | Size and prevalence of the whole phenotyped population before ascertainment. See [phenotyped_population.yaml](#phenotyped_populationyaml) |
| `report.yaml` | `simace/analysis/analyze.py` | The per-replicate report. See [report.yaml](#reportyaml) |
| `plot_payload.yaml` | `simace/analysis/analyze.py` | Dense arrays for the incidence and censoring plots |
| `plotting_sample.parquet` | `simace/analysis/analyze.py` | A downsampled join of traits and pedigree for scatter plots |
| `timing.tsv` | `simace run` | One row per stage: `stage`, `wall_s`, `max_rss_mb` (the largest single process's peak resident memory), `tree_peak_mb` (the peak memory of the stage and every process it starts together, empty without a delegated cgroup), `exit_code`. See [Stage timing](#stage-timing) |
| `validation.yaml` | `simace validate` | On-demand checks, written only when `simace validate` has run on the replicate; a recompute removes it. See [validation.yaml](#validationyaml) |
| `run.yaml` | `simace run` | Written after every stage succeeds, or every stage up to `--until`. Records the scenario, replicate, seed, parameters, the stages run, and results `layout` (2) the replicate was computed with, plus the simace version and git ref (`source`) that built it and, under `platforms`, the platform each stage ran on (OS, CPU architecture, package versions, BLAS kernel). A rerun skips the replicate only when this matches and every other file above exists. See [Running the pipeline](running-the-pipeline.md#rerun-and-resume) |

Every stage writes each output to a temporary `<name>.<random>.tmp` beside it
and renames it into place when it finishes, so a file under its final name is
always complete, even when two commands write the same output at once.

`results/{folder}/{scenario}/.run.lock` holds the pid of the last
`simace run` of the scenario. A running `simace run` keeps it locked so a
second run of the same scenario refuses to start.

This file set is results layout 2
([ADR 0021](../adr/0021-two-canonical-replicate-parquets.md)). A replicate
written before it holds `pedigree.full.parquet`, a selected `pedigree.parquet`,
and `trait*.parquet` files instead, reads as stale, and is recomputed only
with `--force` ([Running the pipeline](running-the-pipeline.md#rerun-and-resume)).

`cohort.parquet` holds outcomes only. To get generation, sex, family links,
variance components, or liabilities, rebuild the analysis frames from the two
files and join on `id`:

```python
from simace.core.cohort import read_cohort, read_pedigree, selected_views
from simace.core.trait_schema import hydrate_trait

rep = "results/test/small_test/rep1"
views = selected_views(read_pedigree(f"{rep}/pedigree.parquet"), read_cohort(f"{rep}/cohort.parquet"))
sample = hydrate_trait(views.trait, views.pedigree, kind="censored")
```

`views.trait` is the analysis sample and `views.pedigree` the analysis
pedigree. `read_pedigree` and `read_cohort` refuse a file without the
Parquet key-value metadata `simace_layout=2`, so a selected
`pedigree.parquet` from an older replicate is never read as the recorded
pedigree.

## Per-scenario and per-folder files

| File | Description |
|---|---|
| `results/{folder}/{scenario}/plots/*.png` | Scenario plots. [Interpreting results](interpreting-results.md) lists them |
| `results/{folder}/{scenario}/plots/atlas.html` | All scenario plots in one HTML file, with captions, a parameter page, and Table 1 |
| `results/{folder}/{scenario}/plots/atlas.pdf` | The same atlas as a PDF. Built on demand ([ADR 0010](../adr/0010-html-primary-atlas-rendering.md)) |
| `results/{folder}/{scenario}/plots/plots.yaml` | Which replicates' `run.yaml` files the plots and atlas were built from, and the atlas files written. `simace ls` reads it to report the plots as current, stale, or absent |
| `results/{folder}/{scenario}/plots/timing.tsv` | Wall time and peak memory of the `plot`, `atlas`, and (with `--format pdf`) `atlas-pdf` stages |
| `results/{folder}/{scenario}/validation_summary.yaml` | The scenario's calibrated-test verdict, written by `simace validate`. See [validation_summary.yaml](#validation_summaryyaml) |
| `results/{folder}/validation_summary.yaml` | The folder's calibrated-test verdict, written by `simace validate` with the folder as its target. See [validation_summary.yaml](#validation_summaryyaml) |
| `results/{folder}/report_summary.tsv` | One row per replicate across every scenario in the folder, written by `simace gather`. See [report_summary.tsv](#report_summarytsv) |
| `results/{folder}/verdicts.tsv` | `simace gather`'s copy of the folder's and each scenario's verdict. See [verdicts.tsv](#verdictstsv) |
| `results/{folder}/plots/*.png` | Validation plots comparing scenarios, including `verdict.png`, drawn from the folder's verdict |
| `results/{folder}/plots/atlas.html`, `atlas.pdf` | The validation plots as an atlas. Its first page is the folder's verdict, a placeholder until `simace validate` has decided one |
| `logs/{folder}/{scenario}/rep{rep}/{stage}.log` | One log per stage: `simulate`, `cohort`, `analyze`. `cohort.log` gives the wall time and peak memory of each of its phases: phenotype, censor, ascertain |
| `logs/{folder}/{scenario}/{plot,atlas,atlas-pdf}.log` | The scenario plot and atlas logs |

Image files use the extension set by `plot_format`, `png` by default.

## Parquet columns

### pedigree.parquet

Column types below are what `results/test/small_test/rep1/pedigree.parquet`
holds at this commit. This command prints the schema of any parquet file in
the tree:

```bash
pixi run python -c "import pyarrow.parquet as pq, sys; print(pq.read_schema(sys.argv[1]))" results/test/small_test/rep1/pedigree.parquet
```

| Column | Type | Description |
|---|---|---|
| `id` | int32 | Individual identifier |
| `sex` | int8 | 0 is female, 1 is male |
| `mother`, `father` | int32 | Parent identifiers. -1 when the parent is outside the recorded pedigree |
| `twin` | int32 | Identifier of the monozygotic twin. -1 when there is none |
| `generation` | int32 | 0 is the oldest recorded generation |
| `household_id` | int32 | Group that shares the common environment. Assigned by mother |
| `A1`, `C1`, `E1`, `A2`, `C2`, `E2` | float32 | Variance components for trait 1 and trait 2 |
| `liability1`, `liability2` | float64 | `A + C + E` for each trait |

### cohort.parquet

One row per member of the analysis pedigree, in `pedigree.parquet` row
order. On rows of the analysis sample, `affected1` is not null and so is
every column below except `t1` and `t2`. On the other rows, the ancestors the
sample needs, every column except `id` is null.

| Column | Type | Description |
|---|---|---|
| `id` | int32 | Individual identifier |
| `t1`, `t2` | float32 | Onset age before censoring. May be null on a sample row, meaning no onset ([ADR 0019](../adr/0019-null-raw-onset-censoring-semantics.md)) |
| `death_age` | float32 | Age at death from the competing-risk mortality |
| `t_observed1`, `t_observed2` | float32 | Onset age after age-window and death censoring |
| `age_censored1`, `age_censored2` | bool | True when onset falls outside the generation's observation window |
| `death_censored1`, `death_censored2` | bool | True when death precedes onset |
| `affected1`, `affected2` | bool | True when the individual is neither age-censored nor death-censored |

## YAML files

### params.yaml

A flat mapping of the parameters this replicate ran with. Keys at this commit:
`seed`, `rep`, `N`, `G_ped`, `G_sim`, `A1`, `C1`, `E1`, `A2`, `C2`, `E2`,
`rA`, `rC`, `rE`, `mating_model`, `mating_lambda`, `p_mztwin`, `assort1`,
`assort2`, `max_degree`, `skip_ne_coancestry`, and `simace_version`.
`max_degree` and `skip_ne_coancestry` record the analysis controls that apply
to the replicate. `seed` is the base seed plus `rep - 1`. To list the keys,
run:

```bash
grep -o '^[a-zA-Z_0-9]*' results/test/small_test/rep1/params.yaml
```

### report.yaml

`simace/analysis/analyze.py` writes the report through `run_analysis`
([ADR 0008](../adr/0008-curated-analyze-report.md)). `schema.version` is 2.
The report holds scalars, small tables, and per-generation summaries. Dense
arrays go to `plot_payload.yaml`.

Every value is tagged with one of four population scopes.

| Scope | Population |
|---|---|
| `recorded_pedigree` | Every individual in `pedigree.parquet` |
| `phenotyped_population` | Every individual in the trailing `G_pheno` generations, after censoring and before ascertainment. Summarized in `phenotyped_population.yaml` |
| `analysis_sample` | Every row of `cohort.parquet` with `affected1` not null |
| `analysis_pedigree` | Every row of `cohort.parquet`, with its pedigree columns from `pedigree.parquet` |

| Top-level key | Contents |
|---|---|
| `schema` | `name: simace_report` and `version: 2` |
| `replicate` | `folder`, `scenario`, `rep`, `seed` |
| `inputs` | The resolved `parameters`, plus `trait_model` and `ascertainment` summaries |
| `scopes` | For each scope, the source file, `n_individuals`, and `n_generations`. The analysis pedigree adds `ancestor_closure_ratio` |
| `quality_checks` | One row per check with `id`, `scope`, `severity`, `status`, `observed`, `expected`, `tolerance`, `message`, plus a `summary`. The sibling correlations (`dz_sibling_*`, `half_sib_*`) are exact over every full-sib and half-sib pair of the recorded pedigree, and the `n_pairs` in their messages is the true pair count ([ADR 0022](../adr/0022-relationship-moments.md)) |
| `truth` | Realized values on `recorded_pedigree`: variance components and liability heritability per trait, with `realized_by_generation`, plus `cross_trait`, `family_structure`, and `assortative_mating` |
| `observed` | Descriptive statistics per scope. `ascertainment` holds affected fractions before and after sampling, enrichment, and the retained fraction |
| `estimators` | Heritability estimates, split into `observed_scale` from affected status and `liability_scale` from twin, sibling, and parent-offspring pairs |

### phenotyped_population.yaml

The `cohort` stage writes this summary while it holds the censored outcomes
of the whole phenotyped population, which are not stored per individual. The
analyze stage reads it for the `phenotyped_population` scope and the
before-and-after comparison in `observed.ascertainment`.

| Key | Contents |
|---|---|
| `n_individuals` | Number of phenotyped individuals |
| `n_generations` | Number of phenotyped generations, `G_pheno` |
| `prevalence` | Affected fraction per trait (`trait1`, `trait2`), and the same per generation under `by_generation`, keyed by `generation` |

### validation.yaml

`simace validate <scenario|folder>` writes this file for each complete
replicate (`simace/analysis/validate/on_demand.py`). `simace run` never writes
it, and recomputing the replicate deletes it. A calibrated test records one
replicate's cells and no pass: its verdict is across replicates
([ADR 0028](../adr/0028-analyze-validate-boundary.md)). Every reader ignores a
file without the `schema` block below, with a warning; no file written before
ADR 0028 has one, so rerun `simace validate` on those replicates.

| Key | Contents |
|---|---|
| `schema` | `kind: on_demand_checks`, `version: 1` |
| `simace_version`, `seed` | The simace that ran the checks, and the replicate seed it regenerated from |
| `checks.onset_tau` | Onset τ ([Methods, Onset τ](../concepts/methods.md#onset-τ)), scoped to the phenotyped population (`scope`). `cells` holds one cell per frailty trait and relationship type, `trait{t}_{MZ,FS,MHS,PHS,MO,FO}`, and `within_person` when both traits are frailty. Each has its `status`: `scored`, with `z = (observed − expected) / se`, or `information`, with its `reason`. Each also has `observed`, `expected` (the realized onset-τ expectation), `se`, `numerical_bound`, `tie_share`, `n_pairs`, `n_eff`, `sampled_fraction`, and the `r_eta`, `s1`, `s2`, `tau_oracle` information. `summary` holds `n_scored`, `max_abs_z`, the per-replicate Bonferroni bound `z_bound` = Φ⁻¹(1 − 0.025/`n_scored`) (both empty with nothing scored; a correct simulation exceeds the bound in about 5% of replicates), `skipped_traits` and `entry_cap` |
| `checks.mendelian_residual` | The Mendelian residual A − midparent ([Methods, Sibling inheritance](../concepts/methods.md#sibling-inheritance)), scoped to the recorded pedigree. For each trait with A > 0, `cells` holds `trait{t}_FS`, `trait{t}_MHS` and `trait{t}_PHS` (its correlation, expected 0, with `n_pairs`) and `trait{t}_variance` (its variance, expected A/2, with `n_residuals`). `summary` holds `n_scored`, `max_abs_z` and `z_bound` as for onset τ |
| `checks.household_draw` | The household draw C − b_m·C_mother − b_f·C_father, scoped to the recorded pedigree. For each trait with C > 0, `cells.trait{t}_PHS` holds its paternal half-sib correlation (expected 0), `n_pairs`, and `linked_household_share`, the share of the pairs whose two households share more than one father, a dependence the SE does not see. `summary` as above |
| `checks.total_variance` | Var(A + C + E) over recorded generation 0 ([Methods, Recorded generation 0](../concepts/methods.md#recorded-generation-0)), scoped to `recorded_generation_0`. `cells.trait{t}_total` holds the ddof-0 variance (`observed`), A + C + E at burn-in (`expected`), the household-cluster SE on the relative scale (`se`, with `se_observed` before scaling), `n_rows` and `n_households`. `summary` as above |
| `checks.cross_trait_rC` | r(C1, C2) over recorded generation 0, scoped to `recorded_generation_0`. `cells.rC` holds the correlation, `expected` rC, its household-cluster SE, `n_rows` and `n_households`. `summary` as above |
| `checks.mate_correlation` | Mate correlations per parents' generation g ([Methods, Mate correlation](../concepts/methods.md#mate-correlation)), scoped to `mating_pairs_by_parents_generation`. `cells.g{g}_liability1` and `g{g}_liability2`, plus `g{g}_cross_12` and `g{g}_cross_21` where both traits assort, hold the Pearson correlation over the generation's Mating Pairs (`observed`), the iteration's target (`expected`), its iid sandwich SE and `n_pairs`; where both traits assort also `M_hat`, `p_hat` and `se_iid`, the SE before the finite-population factor √(1 − `p_hat`). `summary` as above |
| `checks.tetrachoric_se` | The pairwise tetrachoric correlations and their clustered SEs ([Methods, Tetrachoric SE](../concepts/methods.md#tetrachoric-se)), copied from the replicate's `report.yaml` and scoped to the analysis sample. `cells` holds one cell per relationship type `{code}`: `trait{t}_{code}` (`tetrachoric`), `gen{g}_trait{t}_{code}` (`tetrachoric_by_generation`), `{sex}_trait{t}_{code}` (`tetrachoric_by_sex`) and `cross_{code}` (`cross_trait_tetrachoric.cross_person`). A scored cell has `observed` (r), `se`, `n_pairs` and `expected_concordant`, and no `expected` or `z`. `summary` holds `n_scored`; its `max_abs_z` and `z_bound` are empty |

A cell's `status` is `scored`, with `observed`, `expected`, `se` and
`z = (observed − expected) / se`; `information`, with its `reason`, when it
cannot be scored (it counts against the verdict's coverage); or
`not_applicable`, with its `reason`, when its quantity is degenerate in the
replicate, such as a residual with zero variance (it is left out of
coverage). Every `tetrachoric_se` cell is `not_applicable` when the report's
`cross_trait_tetrachoric.pairwise_se` is not `clustered` or the analysis
sample has fewer than 60,000 individuals, and one cell with fewer than 20
expected concordant affected pairs, and its scored cells have no
`expected` or `z`: the test is of the SE. A whole check is `not_applicable`, with no cells, when the
scenario gives it none: onset τ with no frailty trait, `mendelian_residual`
with A configured 0 for both traits, `household_draw` with C, and
`total_variance` and `cross_trait_rC` under any C transmission,
`total_variance` also under assortative mating up to burn-in, and
`cross_trait_rC` with C1 or C2 configured 0, or |rC| = 1, and
`mate_correlation` when no recorded mating assorts. Such a check leaves the
verdict instead of making it insufficient.

### validation_summary.yaml

`simace validate` decides each calibrated test across replicates and writes
the verdict here (`simace/analysis/validate/verdict.py`). It writes a
scenario's file only when every complete replicate of the scenario was
validated with every registered test by one build; otherwise it removes the
old file and prints why. It writes the folder's file only when the folder is
a target and every scenario in it has a verdict from one build. Recomputing a
replicate deletes its scenario's verdict and the folder's. Every reader
ignores a file without the `schema` block below, with a warning.

| Key | Contents |
|---|---|
| `schema` | `kind: calibration_verdict`, `version: 1` |
| `simace_version`, `source` | The build that validated the replicates, as in `run.yaml` |
| `family` | `scenario` or `folder` |
| `scenario`, `seed`, `reps` | Scenario file: the scenario, its first replicate seed, and the replicates read, as spans such as `1-100` |
| `folder`, `reps_by_scenario` | Folder file: the folder, and each scenario's first `seed` and `reps` |
| `verdict` | `pass`, `fail`, or `insufficient`. A failed test outranks an insufficient one |
| `n_tests`, `alpha_each` | The Bonferroni family: the number of tests, and each test's level, 0.05 / `n_tests` (empty with no test) |
| `tests` | Scenario file: one entry per calibrated test. For each, `cells.{cell}` holds `coverage` (`scored`, `reps` where the cell applies, `share`), `mean_z` (`n`, `mean`, `bound`) and `sd_z` (`n`, `sd`, and the interval `lo`, `hi`), and `reps_over_bound` holds `reps`, `over_bound` and `allowed`. `tetrachoric_se` has `coverage` and `sd_z` only: its z is (r − the scenario's mean r) / se, and it leaves out a cell that applies in fewer than 20 replicates. Each record has `passed`. A test that cannot be decided is `{insufficient: <reason>}` instead, such as fewer than its 20 replicates, or `tetrachoric_se` with applicable cells but none in 20 replicates. A test that does not apply to the scenario has no entry |
| `scenarios.{scenario}` | Folder file: each scenario's `tests`, decided at the folder's `alpha_each` |
| `pooled` | Folder file: each test over every scenario's replicates pooled per cell, `mean_z` and `sd_z` per cell. It is `{insufficient: <reason>}` when a scenario is below the test's replicate minimum or two scenarios' seed ranges overlap |

Coverage is a requirement, not a test, so it does not count in `n_tests`. Cite
the folder's verdict: it is one family over every scenario's tests and the
pooled ones. [Methods, Onset τ](../concepts/methods.md#onset-τ) gives the
rules. A cell that is not applicable in every replicate has no entry.

### plot_payload.yaml

`schema.version` is 1. The file holds the incidence and censoring arrays such as
`ages`, `observed_values`, and `aj_values`, grouped by scope in the same
layout as `observed`. Where a scalar appears in both files, `report.yaml` is
canonical.

## report_summary.tsv

`simace/analysis/gather.py` writes one row per replicate for every scenario in
the folder. The columns come from `REPORT_SUMMARY_REGISTRY` in
`simace/analysis/report_schema.py`. Each entry names a column and the path
inside `report.yaml` that fills it. `folder`, `scenario`, and `rep` come from
the file path. `simulate_seconds` and `simulate_max_rss_mb` come only from the
`simulate` row of the replicate's `timing.tsv`; they do not describe the whole
pipeline. Read the registry for the full list. Each calibrated test `{test}`
(`onset_tau`, `mendelian_residual`, `household_draw`, `total_variance`,
`cross_trait_rC`, `mate_correlation`, `tetrachoric_se`) has columns from the
replicate's [validation.yaml](#validationyaml), empty when it has none:
`{test}_n_scored`, `{test}_max_abs_z`, `{test}_rep_bound` (its
`summary.z_bound`), and one `{test}_z_{cell}` per cell the test can report,
empty when the cell is not scored. `mate_correlation`'s cells stop at
parents' generation 11. `tetrachoric_se` has no z columns.

## verdicts.tsv

`simace gather` copies the folder's
[validation_summary.yaml](#validation_summaryyaml) and each gathered
scenario's into `results/{folder}/verdicts.tsv`. It decides nothing. The
first row is the folder (`family` `folder`), then one row per scenario,
empty but for its name when the scenario has no verdict. The columns are
`family`, `name`, `verdict`, `n_tests`, `alpha_each`, `reps` (each scenario's
replicates on the folder row), `failed` (the failed tests, by path),
`insufficient` (each undecided test and its reason), `simace_version` and
`source`. When `simace validate` changes a verdict after a gather, it says to
rerun `simace gather`.

## Stage timing

`simace run` runs each stage as its own process and appends one row to the
replicate's `timing.tsv` when the stage exits: `stage`, `wall_s` (elapsed
seconds), `max_rss_mb`, `tree_peak_mb`, and `exit_code`. Both memory columns
are in MiB. The kernel keeps both figures, so no spike is missed and no
column mixes two meters.

- `max_rss_mb` is `ru_maxrss` from `wait4`: the largest lifetime peak of the
  stage process or of any descendant it waited for. It is one process's
  peak, never a sum. It counts mapped shared-library and other file pages.
  It is never below the resident size of `simace run` when it started the
  stage, because the kernel carries the launcher's high-water mark across
  the `exec`.
- `tree_peak_mb` is `memory.peak` of a cgroup v2 cgroup that holds the stage
  and every process it starts: their exact high-water mark together, with
  a shared page counted once. It includes page cache and kernel memory
  charged to the cgroup, so a stage that writes a large file shows it:
  writing a 500 MiB file with `dd` gave a peak of 514 MiB with no anonymous
  memory. A page is charged to the cgroup that first touched it, so shared
  libraries already loaded by another process are not counted. For a
  single-process stage `tree_peak_mb` can be lower than `max_rss_mb`; at
  `small_test`, `simulate` recorded 201 MiB and 96 MiB. For a stage with
  worker processes it is the figure to size a machine from; `plot` recorded
  399 MiB and 1064 MiB.

`tree_peak_mb` needs a delegated cgroup. `simace run` starts one transient
systemd scope per invocation (`systemd-run --user --scope -p Delegate=yes`)
and runs each stage in a child cgroup of it. That needs Linux with cgroup
v2, a systemd user manager that delegates the memory controller, and Linux
5.19 or later for `memory.peak`. It also needs `simace run` itself to sit in
the user manager's cgroup tree, because a stage moves from there into its
child cgroup. Inside a Slurm job it does not: Slurm keeps the job's processes
in its own cgroup, so the move is refused. `simace run` tries one move, with
a memory cap, when it opens the scope, and falls back when that is refused.
When the environment variable
`SIMACE_CGROUP_ROOT` names a cgroup directory whose `cgroup.subtree_control`
enables `memory`, `simace run` puts its stage cgroups there instead;
`tools.benchmark` uses this. Without a delegated cgroup, `simace run` prints
`simace run: no delegated cgroup (<reason>)` once and leaves `tree_peak_mb`
empty.

The scenario's `plots/timing.tsv` holds the same columns for the `plot` and
`atlas` stages. A recomputed replicate starts a fresh `timing.tsv`. Files
written before `tree_peak_mb` existed have four columns; `simace show`,
`simace gather`, and `tools.benchmark` read columns by header name and
accept either.

The reproducible benchmark driver copies these files into an immutable run
directory and adds whole-run memory measurements. See
[Benchmark pipeline performance](benchmarking.md).

## TSV exports

`simace parquet-to-tsv` writes a `.tsv.gz` file next to a parquet file, with
four decimal places by default. [Running the pipeline, Convert parquet to
TSV](running-the-pipeline.md#convert-parquet-to-tsv) has the commands.

## PLINK exports

`simace export-plink` writes a replicate's pedigree as a PLINK `.fam` file,
with `.pheno` and `.twins` sidecars. [Running the pipeline, Export to
PLINK](running-the-pipeline.md#export-to-plink) has the command and the
coding.

## EPIMIGHT outputs

fitACE_epimight writes under `results/{folder}/{scenario}/rep{rep}/epimight/`.
Its [README](https://github.com/rwaples/fitACE_epimight/blob/master/README.md)
documents the files.
