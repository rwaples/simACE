# Project structure

## Repository layout

```
simACE/
├── pixi.toml, pixi.lock                 # Authoritative environment pins (ADR 0016)
├── config/
│   ├── _default.yaml                    # Default simulation parameters
│   └── {folder}.yaml                    # Per-folder scenario definitions
│
├── simace/                              # Simulation package (pip install -e .)
│   ├── __init__.py                       # Package init
│   ├── __main__.py                       # `python -m simace` runs the `simace` command
│   ├── config.py                         # Config resolution and parameter coercion
│   ├── cli/                              # The `simace` command (ADR 0020)
│   │   ├── __init__.py                   # Subcommand table; dispatches to each stage's cli(argv, prog)
│   │   ├── run.py                        # `simace run`: every rep of a scenario, then plots and atlas
│   │   ├── launch.py                     # Stage subprocesses: environment, memory peaks and cap, timing.tsv
│   │   ├── status.py                     # Scenario lookup and rep/plot state on disk (run, ls, show, gather)
│   │   ├── cgroups.py                    # Per-stage cgroups: exact memory peaks and the --max-memory limit
│   │   ├── cohort_stage.py               # `simace cohort`: phenotype, censor, and ascertain in one process (ADR 0021)
│   │   ├── stages.py                     # Per-rep stage sequence as argv builders
│   │   ├── layout.py                     # Layout and RepArtifact: the results/ and logs/ path convention
│   │   ├── manifest.py                   # Per-rep run.yaml: complete, stale, or absent
│   │   ├── gather.py                     # `simace gather`: folder summary and validation atlas
│   │   └── inspect.py                    # `simace show` and `simace ls`
│   ├── core/                             # Shared infrastructure
│   │   ├── _numba_utils.py               # Shared Numba-compiled utilities
│   │   ├── cli_base.py                   # Shared CLI boilerplate and flag parsers for structured values
│   │   ├── cohort.py                     # cohort.parquet: builder, invariants, selected_views, layout-marked readers and writers
│   │   ├── compute_hazard_terms.py       # Baseline hazard computation for parametric survival models
│   │   ├── numerics.py                   # safe_corrcoef, numba-accelerated helpers
│   │   ├── parquet.py                    # Parquet reader/writer with dtype narrowing and the null contract
│   │   ├── parquet_to_tsv.py             # `simace parquet-to-tsv`
│   │   ├── pedigree_arrays.py            # Pedigree columns as numpy arrays, addressable by id
│   │   ├── pedigree_filter.py            # Filter a pedigree to observed IDs plus their ancestors
│   │   ├── plink_export.py               # `simace export-plink`: .fam, .pheno and .twins
│   │   ├── publish.py                    # Atomic output publication (<path>.<random>.tmp, then rename)
│   │   ├── relationships.py              # Relationship-pair and sex vocabulary (kinship read from pedigree_graph RELATIONSHIPS)
│   │   ├── schema.py                     # PEDIGREE schema and hydrated in-memory trait schemas
│   │   ├── stage.py                      # @stage decorator: input/output schema assertions on stage functions
│   │   ├── trait_schema.py               # Outcomes-only trait file schemas (RAW_TRAIT, CENSORED_TRAIT) and hydrate_trait
│   │   └── yaml_io.py                    # load_yaml, dump_yaml helpers
│   ├── simulation/
│   │   ├── simulate.py                   # run_simulation and the simulate stage CLI
│   │   ├── mating.py                     # One generation's mating: slots, partner pairing, offspring, twins
│   │   ├── pairing_kernels.py            # Numba kernels for pairing (midparent, Metropolis, k-d match)
│   │   ├── reproduce.py                  # Offspring A, C and E components
│   │   ├── pedigree_buffers.py           # Component-matrix layout and preallocated pedigree arrays
│   │   ├── params.py                     # Validated parameter record for run_simulation
│   │   ├── assortment.py                 # Standard-mating assortative-mating plan
│   │   ├── mate_correlation.py           # Expected mate liability correlation matrix
│   │   ├── am_equilibrium.py             # Assortative-mating additive-variance equilibrium
│   │   └── emit_params.py                # Build params.yaml (the fitACE-facing parameter echo)
│   ├── phenotype/
│   │   ├── runner.py                     # run_phenotype dispatcher and CLI (re-exported from __init__.py)
│   │   ├── hazards.py                    # Baseline-hazard registry (Weibull, exponential, Gompertz, and three more)
│   │   ├── _kernels.py                   # Numba kernels for hazards and first_passage, imported at call time
│   │   ├── blended_post.py               # Post-hoc blended-diagnosis transform
│   │   ├── models/                       # PhenotypeModel subclasses (one file per family)
│   │   │   ├── _base.py                  # PhenotypeModel ABC
│   │   │   ├── _prevalence.py            # Prevalence resolution shared by threshold-based models
│   │   │   ├── adult.py                  # ADuLT
│   │   │   ├── cure_frailty.py           # Mixture cure-frailty
│   │   │   ├── first_passage.py          # First-passage time
│   │   │   ├── frailty.py                # Proportional-hazards frailty
│   │   │   └── simple_ltm.py             # Simple liability threshold
│   │   └── _prototypes/                  # Experimental models not wired into the dispatcher
│   ├── censoring/
│   │   └── censor.py                     # Age-window and competing-risk death censoring
│   ├── ascertainment/
│   │   ├── __init__.py                   # Stage docstring and re-exports
│   │   └── runner.py                     # run_ascertainment: dropout, case-weighted N_sample, pedigree closure, CLI (per ADR 0001)
│   ├── analysis/
│   │   ├── analyze.py                    # Combined Analyze stage: produce the curated report.yaml
│   │   ├── report.py                     # Assemble the curated report from the quality report + SampleStats
│   │   ├── sample_stats.py               # SampleStats: the analysis sample's and pedigree's stats, in report shape
│   │   ├── report_schema.py              # Schema constants and contract checks for the report
│   │   ├── gather.py                     # Gather per-replicate report summaries into report_summary.tsv
│   │   ├── mate_correlation.py           # Mate correlations of pedigree columns (pg-phenotype)
│   │   ├── midparent.py                  # Midparent-offspring regressions shared by stats, validation, and plots
│   │   ├── stats/                        # Per-concern stats package
│   │   │   ├── runner.py                 # build_stats_report: the stats, as a SampleStats
│   │   │   ├── moments.py                # Relationship moments of the analysis sample (one engine pass, ADR 0022)
│   │   │   ├── correlations.py           # Pairwise correlations, parent-offspring regressions, h² estimators
│   │   │   ├── tetrachoric.py            # Tetrachoric correlation primitives
│   │   │   ├── pair_tetrachoric.py       # Analyze's pairwise tetrachoric sections, clustered SE (pg-phenotype)
│   │   │   ├── pedigree.py               # Family size and parent-presence summaries
│   │   │   ├── incidence.py              # Prevalence, mortality, cumulative incidence, joint affection
│   │   │   ├── censoring.py              # Censoring window, confusion matrix, cascade, person-years
│   │   │   ├── effective_size.py         # Per-rep effective population size summary
│   │   │   ├── heritability.py           # GE-covariance and SNP-like h², Dempster-Lerner factor
│   │   │   ├── naive_h2.py               # Falconer and the other naive h² estimators, one definition
│   │   │   ├── pedigree_estimates.py     # One replicate's pedigree estimates for cross-scenario comparisons
│   │   │   └── sampling.py               # Downsampling for scatter/histogram plot inputs
│   │   ├── quality/                      # Analyze's quality checks (one module per check family; ADR 0028)
│   │   │   ├── runner.py                 # build_quality_report: every family's result, as a QualityReport
│   │   │   ├── check.py                  # QualityCheck, FamilyResult and the shared measurement records
│   │   │   ├── structural.py, statistical.py, c_transmission.py
│   │   │   ├── heritability.py, twins.py, half_sibs.py, consanguinity.py
│   │   │   ├── assortative_mating.py, am_equilibrium.py, am_relatedness.py
│   │   │   ├── population.py
│   │   │   └── _common.py                # Shared check helpers
│   │   └── validate/                     # simace validate's on-demand checks and verdicts (ADR 0027, 0028)
│   │       ├── calibrated.py             # RepInputs, CalibratedTest, per-cell results
│   │       ├── on_demand.py              # Check registry, run_on_demand, validation.yaml schema
│   │       ├── onset_tau.py              # Onset τ for frailty traits
│   │       ├── runner.py                 # Per-rep `simace validate --checks` primitive
│   │       ├── schema_file.py            # Reads schema'd validation.yaml / validation_summary.yaml
│   │       ├── tetrachoric_se.py         # Tetrachoric SE calibrated test, cells from report.yaml (ADR 0037)
│   │       └── verdict.py                # Rules across reps, Bonferroni families, validation_summary.yaml
│   └── plotting/
│       ├── plot_utils.py                 # Shared plotting helpers (finalize_plot, violin, heatmap)
│       ├── plot_style.py                 # Color palette and shared style tokens
│       ├── plot_phenotype.py             # Phenotype plot orchestrator + CLI
│       ├── plot_distributions.py         # Mortality, age-at-onset, cumulative incidence
│       ├── plot_liability.py             # Joint liability, violin, affection plots
│       ├── plot_correlations.py          # Tetrachoric + parent-offspring correlations
│       ├── plot_heritability.py          # Heritability plots by generation and by sex
│       ├── plot_pedigree_counts.py       # Pedigree relationship pair counts diagram
│       ├── plot_effective_size.py        # Effective-size atlas plots
│       ├── plot_am_equilibrium.py        # Assortative-mating equilibrium plot
│       ├── plot_validation.py            # Validation summary plots
│       ├── compare/                      # Cross-scenario comparison figures for the Examples pages
│       │   ├── _inputs.py                # ScenarioReps (label + replicate dirs), group_reps
│       │   ├── _draw.py                  # Rep envelopes, envelope lines, grouped bars, save
│       │   ├── estimates.py              # report.yaml readers for the figures
│       │   ├── trajectory.py             # Realized variance components per generation
│       │   ├── am.py                     # Assortative-mating figures
│       │   ├── increasing_e.py           # Time-varying E figures
│       │   └── observed_scale.py         # Observed- vs liability-scale h²
│       ├── atlas_manifest.py             # Atlas registry: ordered plots and section breaks
│       ├── render_atlas.py               # Format-dispatching seam for atlas rendering
│       ├── plot_atlas_html.py            # Single-page HTML atlas (the default artifact)
│       ├── plot_atlas.py                 # Multi-page PDF atlas (on demand)
│       ├── stats_report.py               # Parse report.yaml + plot_payload.yaml into the typed ReportView
│       ├── scenario_atlas.py             # `simace atlas`: the scenario atlas
│       ├── plot_pipeline.py              # Pipeline stage diagram
│       └── plot_table1.py                # Epidemiological Table 1
│
├── fitACE/                              # Model-fitting monorepo checkout (gitignored, see Repo Map)
│
├── scripts/
│   ├── examples/                         # Cross-scenario comparison figures for the Examples pages
│   ├── verify/                           # Fresh-machine install verification
│   └── *.py                              # Standalone helpers: sweep generators, results audit
├── tools/                               # Maintenance tooling (release.py, benchmark driver, family typecheck)
├── tests/                               # Mirrors simace/ sub-package structure
├── docs/                                # MkDocs sources, ADRs, plans
├── external/                            # Reference implementations plus the pedigree-graph, pedsum, pg-phenotype and companion repo checkouts (gitignored)
├── results/{folder}/{scenario}/         # Per-scenario outputs, including each rep's run.yaml and timing.tsv
└── logs/{folder}/{scenario}/            # One log per stage
```

## Repo map

Thirteen repos, all under `rwaples/` on GitHub. simACE is the umbrella working
directory. The others are checkouts inside it, gitignored from simACE, with
no submodules. Since ADR 0017 fitACE is a monorepo. The method packages, the
`ace_iter_reml` C++ source, and the `tetraher_simace` LDAK fork live in
subdirectories of `./fitACE/`.

The first six are the family checkouts.
`tools/family_repos.py::checkout_repos()` is the source of truth for their
paths, used by maintenance tools. The last seven are companion repos that
those tools leave out; only the `/push` skill knows them.

| Repo | Visibility | Local path | Role |
|---|---|---|---|
| [`simACE`](https://github.com/rwaples/simACE) | public | `.` (this repo) | Simulation pipeline: simulate, phenotype, censor, ascertain, analyze, plot |
| [`fitACE`](https://github.com/rwaples/fitACE) | private | `./fitACE/` | Model-fitting monorepo: core + its own Snakemake orchestrator + method packages in `fitACE_<x>/` subdirs (PCGC, iter/sparse REML + the `ace_iter_reml` C++ source under `fitACE_iter_reml/`, TetraHer + the `tetraher_simace` LDAK fork, PA-FGRS, Stan, frailty). Consumes simACE outputs. |
| [`fitACE_epimight`](https://github.com/rwaples/fitACE_epimight) | private | `./fitACE/fitACE_epimight/` | EPIMIGHT integration: long-form input emitter, R driver, Snakemake rules, atlas/bias plotting. Its own repo, tracking the BioPsyk/epimight R upstream; included by `fitACE/Snakefile`. |
| [`pedigree-graph`](https://github.com/rwaples/pedigree-graph) | public | `./external/pedigree-graph/` | Rust pedigree relationship extraction and kinship computation. |
| [`pedsum`](https://github.com/rwaples/pedsum) | public | `./external/pedsum/` | Pedigree summary CLI: structure, relatedness, inbreeding, Ne estimators. Built on `pedigree-graph`. |
| [`pg-phenotype`](https://github.com/rwaples/pg-phenotype) | public | `./external/pg-phenotype/` | Phenotypes in a pedigree on pedigree-graph's core (Rust, Python, R): PA-FGRS and the mate correlation. simACE computes its mate correlations with it. |
| [`pedsum-validate`](https://github.com/rwaples/pedsum-validate) | public | `./external/pedsum-validate/` | Checks pedsum against statistics published for public pedigrees (purgeR, GENLIB, Dryad studbooks and wild populations). |
| [`pg-phenotype-validate`](https://github.com/rwaples/pg-phenotype-validate) | public | `./external/pg-phenotype-validate/` | Checks both pg-phenotype bindings, pinned to a release pair, against outside R oracles (polycor, psych, sandwich, survival, cmprsk) and published PA-FGRS values. |
| [`pedigree-graph-validate`](https://github.com/rwaples/pedigree-graph-validate) | public | `./external/pedigree-graph-validate/` | Checks both pedigree-graph bindings, pinned to a release pair, against outside R software: kinship and F (kinship2, ribd, GENLIB, nadiv, pedigreeTools, AGHmatrix, purgeR), relationship classification (verbalisr) and Ne and lineage statistics (purgeR, with published values). |
| [`simACE-validate`](https://github.com/rwaples/simACE-validate) | public | `./external/simACE-validate/` | Checks simACE's simulations, pinned to a family tag, against code it does not share: an R liability oracle (nadiv inbreeding), msprime gene-drop (kinship2 IBD, cross-checked with ped-sim) and SLiM pedigree structure. Also hosts the tskit/tstrait gene-drop pipeline that was `scripts/gene_drop/`, in `tskit_pipeline/`. |
| [`formal-validate`](https://github.com/rwaples/formal-validate) | private | `./external/formal-validate/` | Formal models of the family's code, checked with TLA+/TLC: `simace run`'s rep lifecycle and pedigree-graph's watched relationship calls. Each model's check runs the conformance tests that stay in the product repo, then TLC; its pixi env pins Java. |
| [`multimight`](https://github.com/rwaples/multimight) | public | `./external/multimight/` | Converts a simACE replicate into an EPIMIGHT input pool (R), with a per-proband check of its relative counts against pedigree-graph. |
| [`nordic-geno-epimight`](https://github.com/rwaples/nordic-geno-epimight) | public | `./external/nordic-geno-epimight/` | Runs EPIMIGHT heritability and genetic correlation on register data, with input checks and pedigree-pair sandwich standard errors. |

Each nested repo has its own `origin` wired to the matching GitHub repo.
The build artifacts `build-fp*/`, `ldak6.2.simace`, and the Stan binaries are
gitignored. After a fresh checkout, rebuild them inside `./fitACE/`. The
`coordinated-release` skill runs the same builds at release time.
