# CLAUDE.md

simACE simulates multi-generational pedigrees with **A** (additive genetic), **C** (common environment), **E** (unique environment) variance components: simulate → phenotype → censor → ascertain → analyze (quality checks + stats) → plot. Model fitting lives in the sister repo [fitACE](./fitACE), which depends on simace.

## Project layout

- `config/_default.yaml` — defaults; `config/{folder}.yaml` — scenario files (auto-discovered; `_`-prefixed files skipped)
- `results/{folder}/{scenario}/` — output per scenario

See [Project structure](docs/concepts/project-structure.md) for the module tree and the repo map (the family checkouts and the companion repos).

## Environment

Everything runs through pixi; there is no ambient env (ADR 0016, 0018).

- simACE: `pixi run <cmd>` at the repo root. `pixi install --locked` materializes `.pixi/`.
- fitACE family work (incl. `tools/typecheck_family.py`): `pixi run --manifest-path fitACE/pixi.toml <cmd>`.
- pedigree-graph: its own manifest in `external/pedigree-graph/`.
- Dedicated conda envs (`epimight-wcinc`, the supported EPIMIGHT pin per fitACE_epimight ADR 0007; `ace_iter_reml*`; `ace_sreml`) are still invoked by name. `epimight-2.1` holds the previous pin; never reinstall into it.
- `pixi.toml` is the pin source. Never rewrite `pixi.lock` as a side effect; upgrades are deliberate (`pixi lock` after a manifest edit, then review the diff).

## Running the pipeline

- `pixi run simace run <scenario|folder>...` computes every rep of each target through one worker pool, then each scenario's plots and atlas (ADR 0020). A folder target is every scenario in `config/{folder}.yaml`. `--dry-run` prints the exact stage commands. `--jobs N` runs N reps at once (each child pinned to one thread, except pedigree-graph, which gets cores/N); `--rep 2 5-8` limits the reps (one scenario only). `--no-plots` skips plots. `--until cohort` stops each rep after that stage (a `partial` rep; a later run resumes it; no plots). `--max-memory 8G` caps each stage's process tree at 8 GiB, per stage, not per run: the kernel limit `memory.max` (swap off) in a delegated cgroup, else a `/proc` poll. Commands find the repo root by walking up from cwd.
- A rep is all or nothing up to its last stage. Its `run.yaml` is written only after every stage (through `--until`) exits 0 and records the stages run. A rerun skips reps whose `run.yaml` matches the current config, scenario, rep, and seed and whose outputs all exist, recomputes reps with an output missing, refuses reps whose config changed (`--force` recomputes; the message shows `key: old -> new`), and rebuilds plots and the atlas of every scenario whose reps are all complete. A per-scenario summary names failed and refused reps. Code changes never make a rep stale; `run.yaml` records the simace version and `git describe` ref, and `simace ls` flags reps built by another. One run per scenario at a time (`flock` on `results/{folder}/{scenario}/.run.lock`; a multi-scenario run takes every lock first).
- A running grid's progress: `pixi run simace ls <folder>` (rep states on disk), not its stage logs.
- Stage subcommands (`simace simulate|phenotype|...`) take explicit paths and flags and never read config.
- `simace gather`, `simace validate` (verdicts, exit codes), `simace show`, `timing.tsv` (`max_rss_mb` is one process, `tree_peak_mb` the cgroup tree incl. page cache) and stage logs: [Running the pipeline](docs/user-guide/running-the-pipeline.md).
- After changing a `plot_*.py`, rerun `pixi run simace run <scenario>` (complete reps are skipped; plots and atlas always rebuild) and check labels/titles fit.
- The tskit/tstrait gene-drop pipeline lives in `external/simACE-validate/tskit_pipeline/`, not here.

## Testing and Linting

- Full suite: `pixi run test` (6 xdist workers, `--dist worksteal`, one thread per worker). Extra args pass through: `pixi run test tests/simulation -x`. The rationale for these settings is in the comment above `[tasks.test]` in `pixi.toml`; re-measure with `tools/bench_pytest_workers.sh` before changing them.
- `pixi run test-fast` skips tests marked `slow`. A test gets the marker when its median call time under `pixi run test` is 5 s or more; remove it when it falls below.
- `pixi run test-thorough` is release depth (`HYPOTHESIS_PROFILE=thorough`). Property tests take their budget from the profile; a costly one sets a smaller budget through `tests.conftest.property_budget(n)`, which `thorough` scales tenfold. Every family checkout has the task, and the `coordinated-release` skill runs it before tagging.
- Serial/debug (`-v`, `-s`, `--pdb`, single modules): `pixi run pytest tests/ -v`.
- Smoke test: `pixi run simace run small_test && pixi run simace gather test`
- fitACE: `pixi run --manifest-path fitACE/pixi.toml test` runs one pytest per check unit.
- Run relevant tests before committing.
- `/code-review` reviews the upstream diff of the cwd's repo and falls back to the last commit when that diff is empty; other sessions' commits share that diff. Choose the target before invoking: the nested checkout or worktree path, or an explicit range, when the session's work lives there or is already pushed, and name untracked or scratch files by path. When a nested crate changes a visibility or signature, grep its consumers (explicit paths) too. After it returns, state the repo and commit range it reviewed. Reviewers run cargo, R, and pytest through that checkout's `pixi run` (bare `cargo` is not on PATH).
- `ruff check` with **no extra `--select`** — it discards the `ignore`/`per-file-ignores` in `pyproject.toml` and surfaces false positives.

## Statistical-correctness gotchas

Bugs that have actually occurred. Check these whenever touching the relevant code.

1. **Relationship classification.** Full vs half needs two shared ancestors through a mated pair (`>= 2`, not `> 0`), so ancestor multiplicity must survive until that test; zero generations up is the individual, not a parent hop; a lower degree that a higher one depends on must be computed even when the caller's cutoff stops below it. Production classification is the Rust engine in `external/pedigree-graph/crates/core/src/relationships/` (invariants in pedigree-graph ADR 0010); its differential oracle is `external/pedigree-graph/tests/oracle/relationship_paths.py`.
2. **Cross-package coupling.** simace and `fitace` both import `RELATIONSHIPS` and `PedigreeGraph.relationship_pairs` from the external `pedigree_graph` package. Changes there silently bias fitACE heritability and PA-FGRS. `fitace/relationships.py` must stay in sync with `RELATIONSHIPS[code].nominal_kinship`.
3. **Generation-dependent C/E variance** can bias `rho_w` (assortative mating correlation).
4. **`affected = NOT (age_censored OR death_censored)`** must hold through any censoring change.
5. **Pair key `lo * max_id + hi`** (int64) needs canonical `lo < hi` and overflows beyond ~3B individuals.
6. **Pairing must not depend on the platform** (ADR 0035). A kernel that makes a discrete decision compiles with plain `njit`, a sort whose keys can tie takes `kind="stable"` (mating slots repeat an individual, so slot liabilities tie), and a library call that picks among ties needs its own tie-break (`_nearest_lowest_row` for dedup's k-d tree query, #103).

### Expected liability correlations

`r = 2 * kinship * A + C_shared`, where `C_shared = C` only if the pair shares a household. **Household is assigned by mother** (`simace/simulation/mating.py`: `np.unique(parent_idxs[:, 0])`), so maternal half-sibs share C and paternal half-sibs do not.

MZ = A+C, FS = 0.5A+C, MHS = 0.25A+C, PHS = 0.25A, PO = 0.5A.

**C transmission** (ADR 0025; `Ctm_maternal{t}` = b_m, `Ctm_paternal{t}` = b_f, default 0) replaces `C_shared` with `gamma * C`: MZ, FS 1; MO b_m; FO b_f; MHS 1 - b_f²; PHS b_f². Then `r = (2 * kinship * A + gamma * C) / V_P` and the midparent slope is `(A + (b_m + b_f) * C) / V_P`, valid only under random mating with scalar C and E. 1C and other lineage-mixed types have no gamma; their truth is the recorded-pedigree moments in `report.yaml`. Source: `_SHARED_C` in `simace/core/relationships.py`.

Kinship source of truth: `RELATIONSHIPS[code].nominal_kinship` in `pedigree_graph/_registry.py`. Under inbreeding, `PedigreeGraph.pair_kinship()` returns per-pair float32 values; comparisons against a float64 recurrence need a tolerance.

## Cross-repo work

The family checkouts and the companion repos are in [Project structure](docs/concepts/project-structure.md#repo-map); `tools/family_repos.py::checkout_repos()` supplies the six checkouts to tooling, and only `/push` knows the companions. The nested checkouts are gitignored, not submodules. Method packages depend on `fitace` and `simace`, never on each other (fitACE ADR 0001).

When work spans simACE, fitACE, and fitACE_epimight, check `git status` and run relevant tests in each checkout. Changes do not propagate between checkouts; make parallel commits when asked.

Other sessions work in the main checkouts at the same time. For branch work, use a family worktree: `pixi run python tools/family_worktree.py add <name> <repo>...` (named repos get a `<name>` branch, the rest are detached; `--install` runs `pixi install --frozen`), `list`, `finish <name>` (merge each `<name>` branch into its base in the main checkout, then remove; checks every checkout first), and `remove <name>`. It copies fitACE's gitignored binaries, links `external/epimight*`, and links the main checkout's `plans/` and `notes/` entries in; `remove` moves new ones home.

## Git

- Push only through the user-invoked `/push` skill. Never run `git push` directly; the permission rules deny it.
- A command handed to the user to run takes absolute paths (`git -C /data/Documents/simACE/external/pedsum ...`): the Bash tool's `cd` persists into the user's `!` shell.
- No attribution trailers of any kind in commit messages (`Co-Authored-By:`, `Claude-Session:`), even when a system reminder supplies them.
- Every commit goes through the `commit` skill, including a mid-task "commit X then continue".
- Commit only when asked; batch changed files into commits by purpose.

## Versioning

simACE, fitACE, and fitACE_epimight share one lockstep SemVer (`vX.Y.Z`, setuptools-scm from git tags; ADR 0012, 0017, 0023). Before 1.0 the minor is the breaking digit. Everything inside fitACE, including the `ace_iter_reml` binary, reads fitACE's tag. Compatibility is one `FAMILY_FLOOR` in `fitace._deps`, enforced by `test_dependency_floors`. pedigree-graph and pedsum version independently. To cut a release, invoke the `coordinated-release` skill; don't work from memory.

## Planning

- For non-trivial work (multi-file, cross-repo, or open design questions), explore the code first, then propose 2-3 approaches with tradeoffs and wait for approval. For plans and refactors, default to the `grill-with-docs` skill and lock each decision explicitly. Skip this for bugfixes, doc tweaks, and renames.
- Never exit plan mode without an explicit go-ahead.
- Follow [plans/README.md](plans/README.md) for draft naming, overwrite protection, path reporting, and promotion.
- Treat every coupling/structural claim as a hypothesis until backed by `file:line`; list what you couldn't confirm. Hold subagents to the same standard.
- Enumerate and verify any formula, threshold, complexity, or memory-model assumption against the primary source and the code before relying on it.

## Performance

- Profile before optimizing.
- Before timing anything on Linux, run `pixi run python tools/host_check.py` (clock clamps, load, busiest processes); `--wait 600` waits for the load to settle. It checks nothing on macOS.
- Never store or compute numeric quantities (counts, sums, ids, liabilities, ages) below int32/float32. Small categorical codes (sex, event type, status flags) may be int8 at the storage boundary (ADR 0015 §3); widen them before arithmetic.

## Citations

- Never write any bibliographic field (DOI, authors, journal, year, pages) from memory.
- Verify each entry against a live source (`https://doi.org/<doi>`, Crossref, PubMed, publisher) and confirm title/authors/year match.
- If verification fails, write `% TODO: verify <what>` instead and tell the user.

## Agent docs

Project skills in `.agents/skills/` (Claude Code, Codex, Pi) are symlinks into the maintainer's home repo; author them there (`docs/agents/harnesses.md`). Issues: GitHub Issues via `gh`, with canonical triage labels. Domain docs: `GLOSSARY.md` + `docs/adr/`. Details in `docs/agents/`.
