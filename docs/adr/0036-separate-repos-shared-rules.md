# ADR 0036: The repos stay separate; pins, CI and the check list are stated once

## Status

Proposed 2026-12-15; not implemented. Answers
[#106](https://github.com/rwaples/simACE/issues/106). Amends no earlier ADR:
[ADR 0017](0017-family-monorepo-epimight-cut.md)'s repo cut,
[ADR 0012](0012-lockstep-family-versioning.md) and
[ADR 0023](0023-lockstep-semver.md)'s lockstep version, and
[ADR 0035](0035-supported-platforms-and-reproducibility.md)'s platforms all
stand. It extends ADR 0035 decision 6 (CI on every supported platform) from
simACE to every checkout.

## Context

ADR 0017 cut the family to five repos. Since then pg-phenotype, five
`*-validate` harnesses, formal-validate, multimight and nordic-geno-epimight
have joined the working tree. On 2026-12-15 it held 14 git checkouts and 13
pixi manifests, each manifest with its own lock (`fitACE_epimight` installs
through fitACE's).

Adding the ARM platforms that day (ADR 0035, last consequence but one)
touched most of them in one pass, and #106 lists what that cost. Measured on
the same day:

- **The manifests agree and the locks do not.** Seven manifests ask for
  `ruff 0.17.*`; their locks hold 0.17.1, 0.17.5 and 0.17.7. Four manifests
  ask for `rust >=1.85`; their default environments hold 1.99.0 and
  1.100.1. Adding a platform to a lock left `linux-64` on its old pins, so
  one pg-phenotype lock held two rust versions and one pedsum lock two
  pytest versions, and each failed a check that looked like a platform bug.
- **Three tools differ by intent or by neglect.** Python is `3.15.*` in
  simACE, `3.14.*` in ten manifests and `3.13.*` in poo-validate. fitACE
  pins `numpy 2.4.*` and `pytest 9.1.*` against simACE's 2.5 and 9.2, with
  no comment giving a reason. multimight pins `pedigree-graph ==0.13.0`
  against the `>=0.16,<0.17` every other consumer uses.
- **Ten of the 14 checkouts have no CI**: fitACE, fitACE_epimight, pedsum,
  multimight, formal-validate and the five harnesses. Six manifests outside
  simACE lock `linux-aarch64` and `osx-arm64`, and no job installs either.
  The first native macOS run found failures in three repos
  (pedigree-graph#70 and #71, pedsum#36, pg-phenotype#42).
- **Nothing tests a consumer against an unreleased upstream**, except
  pg-phenotype's `pg-main` job, which runs on Mondays and on dispatch.
- **A red `main` went unreported.** pg-phenotype's R job failed on `main`
  across two pushes (`395061a`, `3a98dad`).
- **Activity is uneven.** In the 90 days to 2026-12-15: simACE 436 commits,
  pedigree-graph 306, pg-phenotype 201, pedsum 191; multimight 4,
  pedigree-graph-validate 9, pg-phenotype-validate 10, formal-validate 18,
  pedsum-validate 27.
- **The package suites are short.** On the latest green runs simACE's three
  platform jobs took 1, 3 and 7 minutes, and no pedigree-graph or
  pg-phenotype job took more than 4.

The costs fall into two kinds. Drift, missing CI and missing cross-repo runs
come from rules that are stated in no single place. Thirteen edits for one
change come from the number of manifests. This ADR removes the first kind
and keeps the second.

## Decision

1. **The repos, manifests and locks stay as they are.** No repo is merged.
   pedigree-graph, pg-phenotype and pedsum have consumers outside the family
   and their own tags. The harnesses stay apart from the code they check.
2. **Shared pins are one table**, `FAMILY_PINS` in `tools/family_repos.py`,
   beside `TY_PIN`. It names a minor series for python, rust, ruff, pytest
   and numpy. A test reads every checkout's `pixi.lock` and fails when a
   platform resolves a tool outside its series, or when two platforms in one
   lock resolve different versions of it. Patch versions may differ between
   repos. A manifest that must differ is listed in the same file with its
   reason. The `requires-pixi` check of
   `tests/test_pixi_pin_consistency.py` stays and the new test sits with it.
3. **The table starts at python 3.14, numpy 2.5, pytest 9.2, rust 1.100 and
   ruff 0.17.** simACE's pixi environment moves from Python 3.15 to 3.14;
   its `requires-python` does not change, and the pip jobs of `test.yml`
   keep covering 3.15. fitACE and the harness locks that sit behind the
   table are relocked. The exceptions on day one are poo-validate's Python
   3.13 and the `msrv` environments' rust 1.85.
4. **One reusable workflow, `family-ci.yml`, lives in simACE.** simACE is
   public, so public and private repos can both call it. Each of the ten
   checkouts without CI gets a caller of about ten lines. pedigree-graph and
   pg-phenotype keep their `ci.yml`, whose Rust, MSRV, R and wheel jobs are
   theirs alone, and add one job that calls the shared workflow.
5. **Every manifest defines a task named `ci`, and that is all the shared
   workflow runs**: `pixi install --locked`, then `pixi run ci`, on each
   platform the manifest declares. A package puts lint, types and its full
   suite in `ci`. A harness puts lint and its input check there, not the
   harness run. `pixi run ci` on a developer's machine is the same list, and
   pedigree-graph's and pg-phenotype's `ci-local` become aliases for it. The
   pre-commit hook keeps linting staged files only.
6. **A consumer develops against a sibling checkout through a second
   manifest, `pixi.dev.toml`**, which names the sibling by path. Its lock is
   gitignored. The five commented-out path overrides are deleted. A test
   keeps the dependency list of `pixi.dev.toml` equal to that of
   `pixi.toml`.
7. **Each consumer tests itself against its upstreams' main branch, nightly
   and on dispatch.** The job checks out the upstream beside the consumer,
   installs `pixi.dev.toml`, and runs `pixi run ci`. It applies to
   pg-phenotype, pedsum, simACE and fitACE. Every upstream is public, so no
   job needs a token. The release procedure dispatches the job on each
   consumer before an upstream tag.
8. **A failed scheduled run opens one `ci-red` issue in the repo that
   failed**, or comments on the open one. The `repo-status` report gains a
   column with each checkout's latest CI state on its main branch and its
   age.
9. **CI does not run the harnesses or commit their results.** Whether
   committed results should come from one named platform is left to
   pg-phenotype-validate#1.
10. **One local command runs a step in every checkout**:
    `tools/family.py lock | install | ci`, over `status_repos()`, on the
    current platform. CI does not run it. A relock through it is
    `pixi update`, so that every platform in a lock is solved together.

## Considered Options

- **Fold the small repos into one harness repo** (pedigree-graph-validate,
  pg-phenotype-validate, pedsum-validate, formal-validate, multimight; 13
  locks to 9). Rejected: the five had 68 commits between them in 90 days,
  so four fewer locks saves little, and the price is a history squash,
  moved result paths, and broken sibling paths in formal-validate's
  `check.sh` scripts and the seven skills that wrap them. formal-validate
  shares no dependency stack with the R-oracle harnesses, and multimight is
  a tool, not a harness. The drift and CI gaps need decisions 2 to 8 either
  way.
- **One pixi workspace for everything.** Rejected: it ends pedigree-graph's
  and pg-phenotype's own release channels and the harnesses' independence,
  and ADR 0017 already rejected the single monorepo. It would not state
  versions once either: environments in one workspace solve separately
  (checked on pixi 0.84.1, where a default environment resolved a package
  from PyPI and a second environment resolved it from a path).
- **Exact versions in the pins table.** Rejected: on the day of measurement
  no two repos would have needed to differ, but any patch release wanted in
  one repo would force a relock of all 13, and a build missing on one
  platform could block a pin.
- **A within-lock check only, with no table.** Rejected: it catches both
  failures of 2026-12-15 but lets fitACE stay a minor behind on numpy and
  pytest unnoticed.
- **A `dev` environment in the main manifest** instead of `pixi.dev.toml`.
  Rejected after a prototype on pixi 0.84.1: the committed lock then records
  the sibling's path, and where the sibling is absent
  `pixi install --locked` fails for every environment, the default
  included, with `lock file not up-to-date with the workspace`. `--frozen`
  still installs. A standalone clone and decision 5 both need `--locked`.
- **Upstream CI runs its consumers before merge.** Rejected: pedigree-graph
  would run four other suites on every push and could not reach private
  fitACE without a stored token.
- **A full suite on `linux-64` and a smoke task elsewhere.** Rejected while
  the longest platform job is 7 minutes: it needs two task lists per repo,
  and a platform bug in a slow test would go unseen.
- **The caller names its own task.** Rejected: the list of checks would live
  in YAML that cannot be run locally.

## Consequences

- **A change to every repo is still 13 edits and 13 relocks.** Decision 10
  makes it one command; it does not make it one file.
- **simACE's locked environment changes.** Moving to Python 3.14 is a new
  environment in the sense of ADR 0035 decision 2. The golden digests pin
  integer and float32 columns and are expected to hold; that is to be
  checked when the lock moves.
- **`pixi.dev.toml` repeats a dependency list** in each consumer, and its
  environment is described by no committed lock.
- **A break from upstream is seen the next day, after it has landed**, not
  before.
- **Callers need `issues: write`** for decision 8.
- **Private repos spend billed minutes.** fitACE, fitACE_epimight,
  formal-validate and poo-validate are private. Of the four, only
  formal-validate declares the ARM platforms.
- **`family-ci.yml` becomes a dependency of every repo's CI**, pedigree-graph
  and pg-phenotype included. A caller pins it by ref.
- **Not settled here.** How fitACE's caller lays out its checkouts: fitACE
  installs simace from `..`, and `fitACE_epimight` is a private checkout
  nested inside it, which a job in either repo can reach only with a token.
  Whether fitACE can solve with numpy 2.5 has not been tried; a cap found
  there becomes a listed exception. nordic-geno-epimight keeps its three
  workflows and its `win-64` platform, and how its `ci` task relates to
  them is open. multimight's `pedigree-graph ==0.13.0` pin is outside the
  table and needs its own issue.
- **The issue's questions.** 1: every boundary is kept (decision 1). 2: no,
  one workspace does not state versions once. 3: decision 2. 4: decision 6.
  5: decision 10, run locally. 6: the harnesses' release pins are untouched.
  7: decision 4. 8: decision 5. 9: decision 7, from the downstream side.
  10: decision 5. 11: decision 9.
