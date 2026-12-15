# ADR 0037: Pairwise tetrachoric sections take pg-phenotype's clustered SE, tested across reps

## Status

Proposed 2026-12-16 for issue #60 and implemented on branch
`simace-calibrated-tests`. Open before acceptance: what Analyze may cost
(Consequences, Cost). Amends
[ADR 0028](0028-analyze-validate-boundary.md) §9: the tetrachoric SE
calibration becomes a calibrated test as §9 says, but with a per-rep step,
and §2's rule gains a second form for a test of an SE.

## Context

Analyze reports a tetrachoric correlation `r` and its `se` per relationship
category in four sections of `observed.analysis_sample`: `tetrachoric`,
`tetrachoric_by_generation`, `tetrachoric_by_sex` and
`cross_trait_tetrachoric.cross_person`. The SE was the two-step sandwich of
the category's 2×2 table, which counts every pair as its own cluster. Pairs
share people, so it was too small: issue #55 measured the SD of `r` across
replicates at a median 1.12 to 1.16 times the mean SE, and simACE and fitACE
labelled it a lower bound.

pg-phenotype 0.5 added the SE that issue asked for (its issue #18 and ADR
0013): `relative_pairs.correlation(..., se=True)` puts two pairs in one
cluster when they share a member or their most recent common ancestor (MRCA).
simACE pins pg-phenotype 0.6. That estimator enters a symmetric category's
pair in both orders; simACE's tables entered it once.

ADR 0028 §9 planned the calibration as a calibrated test "with no per-rep
step", reading `r` and `se` from each rep's `report.yaml`, and left the rule
across reps to this decision. Every other calibrated test has an expected
value and scores a z per cell (`ZCalibration`); this one has an estimate and
an SE and no expected value.

## Decision

1. **`se` in the four pairwise sections is the Relative-Pair Correlation's
   cluster sandwich** (`simace/analysis/stats/pair_tetrachoric.py`). It takes
   two passes over the pairs with `se=True`: one with generations as strata,
   for the pooled, cross-trait and by-generation entries, and one with sexes.
2. **`r` is that estimator's value, fitted on simACE's own tables.** The
   relationship moments already hold each entry's 2×2 table, so `r` costs no
   pass:
   - a parent-offspring pair enters once, offspring then parent; `r` is
     unchanged;
   - a symmetric category's table (MZ, FS, MHS, PHS, 1C) is added to its
     transpose. Its same-trait fit then has one threshold where it had two,
     and its cross-trait fit reads trait 1 of each member against trait 2 of
     the other, where it read one orientation. `r` changes for these
     entries.

   On the six reps compared, this `r` and the one pg-phenotype returns are
   equal bit for bit. `n_pairs`, `liability_r` and the ten-pair minimum are
   unchanged.
3. **`se` is null** where pg-phenotype withholds it (a boundary fit), where
   its cell does not hold the entry's pairs, and in every entry when the
   first pass does not fit pg-phenotype's default memory budget of 1 GiB.
   Analyze logs the refusal and does not try the second pass. `r` does not
   depend on the passes. `cross_trait_tetrachoric.pairwise_se` records which
   SE the four sections hold: `clustered`, or `none` after a refusal. A
   report written before this ADR has no such key.
4. **Strata keep their meaning.** A generation's entry holds the pairs
   whose first member (the offspring of a parent-offspring pair) is in it. A
   sex's entry holds the pairs whose members both have that sex, so `MO` has
   pairs only under `female` and `FO` only under `male`. pg-phenotype files a
   symmetric pair under a stratum only when both members are in it. simACE's
   generations are discrete, so the two rules give the same pairs; an entry
   whose pair count differs from its cell's gets no `se`.
5. **The within-person sections keep the every-row SE.**
   `cross_trait_tetrachoric.same_person` and `same_person_by_generation`
   count one row per person. Their rows are relatives, so that SE is not
   calibrated either (Consequences); pg-phenotype's kinship-kernel SE for it
   needs its covariance pass and is left to a later issue.
6. **The every-pair functions stay** as `compute_tetrachoric` and
   `compute_cross_trait_tetrachoric`, because fitACE's observed-binary stats
   call them (`fitace/ltm/stats.py`), and fitACE's Falconer estimate calls
   `tetrachoric_corr_se` on pair arrays. Their docstrings say what the SE
   ignores. `compute_tetrachoric_by_generation` and
   `compute_tetrachoric_by_sex` had no caller left and are removed.
7. **A calibrated test, `tetrachoric_se`,** in `ON_DEMAND_CHECKS`. Its per-rep
   step copies each pairwise entry of the rep's `report.yaml` into a cell
   (`trait{t}_{code}`, `gen{g}_trait{t}_{code}`, `{sex}_trait{t}_{code}`,
   `cross_{code}`): `observed` is `r`, with `se`, `n_pairs` and
   `expected_concordant`. The step computes nothing; it exists so that the
   verdict reads one file per rep under ADR 0028 §4's one-build rule, and
   `simace validate` needs no second path for a test without one.
8. **Applicability.**
   - The test does not apply to a rep whose report has no clustered SE:
     `pairwise_se` is `none`, or absent, in which case its `se` is the old
     every-pair one and the reason says to recompute the rep.
   - The test does not apply to a rep whose analysis sample has fewer than
     60,000 individuals, the size of the samples its acceptance passed on.
     Every cell is then `not_applicable`, and a scenario whose reps all are
     leaves the verdict family. In smaller samples the SE reads low in some
     cells (Evidence).
   - A cell is `not_applicable` in a rep with fewer than 5 expected
     concordant affected pairs, `n_pairs · K_a · K_b`, where `K` is the
     sample prevalence of each trait: the generation's for a by-generation
     cell, the sample's otherwise. Below 5, some reps of a cell report no SE
     (Evidence), and the reps that do are the ones away from the bound.
   - An applicable cell with no `r` or `se` is information and counts
     against coverage.
9. **The rule across reps, `SeCalibration`.** For one scenario's reps of a
   cell, the ratio is the variance of `r` (ddof 1) over the mean of `se²`,
   and T = (n − 1) · ratio on n − 1 degrees of freedom passes within the χ²
   quantiles at α/2 and 1 − α/2. The record is `sd_z`: √(T/df), the SD of
   `r` over the root-mean-square SE, and the interval on that scale. Per
   scenario: coverage and that test for every cell that applies in at least
   20 reps; a cell that applies in fewer is left out, since a cell near the
   threshold of decision 8 can apply in a handful of reps. Pooled over a
   folder's scenarios: T and its degrees of freedom summed, each scenario
   with its own mean and its own SEs. There is no mean-z test and no
   reps-over-bound count: the cells have no expected value. Minimum 20 reps.
10. **`scripts/se_calibration.py` is deleted.**
    `scripts/tetrachoric_se_study.py` prints the evidence below.

## Evidence

Every table is the output of `scripts/tetrachoric_se_study.py <folder>` on
reps at N = 20,000 with three phenotyped generations, so 60,000 individuals
per sample: `se_calibration` (6 scenarios × 100 reps) and `onset_tau`
(5 × 100). The statistic is decision 9's, the SD of `r` over the
root-mean-square SE; 1 means calibrated and above 1 the SE is too small.

**The every-pair SE fails and the clustered SE passes.** Pooled sections
only, cells with at least 5 expected concordant pairs in at least 20 reps:

| folder | SE | scenario cells, min / median / max | pooled cells, min / median / max | failing |
|---|---|---|---|---|
| `se_calibration` | every pair | 0.924 / 1.187 / 1.650 | 1.123 / 1.188 / 1.395 | 35 of 99 scenario, 18 of 18 pooled |
| `se_calibration` | clustered | 0.852 / 1.018 / 1.237 | 0.965 / 1.030 / 1.095 | 0 |
| `onset_tau` | every pair | 0.896 / 1.175 / 2.188 | 0.981 / 1.175 / 1.643 | 37 of 101 scenario, 14 of 21 pooled |
| `onset_tau` | clustered | 0.814 / 0.993 / 1.174 | 0.948 / 0.996 / 1.086 | 0 |

"Failing" is at α = 0.05 over the table's own tests: 117 for
`se_calibration` (4.27e-04 each) and 122 for `onset_tau` (4.10e-04).

**Expected concordant pairs.** Every `tetrachoric_se` cell of
`se_calibration`, by its mean expected concordant affected pairs:

| expected | scenario cells | cells with an SE in all 100 reps | smallest share of reps with an SE | min / median / max over the reps with one |
|---|---|---|---|---|
| under 1 | 92 | 10 | 0.02 | 0.410 / 0.824 / 1.279 |
| 1 to 2 | 24 | 8 | 0.81 | 0.746 / 0.949 / 1.177 |
| 2 to 5 | 49 | 39 | 0.95 | 0.850 / 1.021 / 1.188 |
| 5 to 10 | 49 | 49 | 1.00 | 0.867 / 1.051 / 1.246 |
| 10 to 20 | 43 | 43 | 1.00 | 0.844 / 1.017 / 1.177 |
| 20 to 50 | 37 | 37 | 1.00 | 0.849 / 1.004 / 1.250 |
| 50 or more | 204 | 204 | 1.00 | 0.751 / 1.006 / 1.237 |

From 5 up, every cell has an SE in every rep.

**Sample size.** Each scenario's median of the statistic over its cells
with at least 5 expected concordant pairs in at least 20 reps. The folders
below 60,000 are `inheritance_calibration` (7 scenarios at N = 1,000) and two
scratch folders that are not in `config/`: `se_cal_lam05_K10`'s parameters at
N = 1,000 to 10,000, and `inh_am_both`'s and `inh_ctm`'s at N = 2,500 to
10,000, 100 reps each.

| individuals in the sample | scenarios | lowest and highest scenario median |
|---|---|---|
| 3,000 | 8 | 1.038 to 1.091 |
| 7,500 | 3 | 1.015 to 1.048 |
| 15,000 | 3 | 0.984 to 1.039 |
| 30,000 | 3 | 1.006 to 1.024 |
| 60,000 | 11 | 0.996 to 1.032 |

With the minimum sample set to 7,500, the scratch folder of
`se_cal_lam05_K10`'s parameters failed 3 `tetrachoric_se` tests of its 366 at
α = 1.37e-04: `gen5_trait2_1C` at N = 10,000 (1.317 against an upper bound of
1.279), and pooled over scenarios `gen4_trait1_PHS` (1.170 against 1.159)
and `gen5_trait2_1C` (1.191 against 1.172). The other scratch folder passed
(748 tests). With no minimum, `inheritance_calibration` failed 2 pooled 1C
cells of its 678 tests (1.113 against 1.108, and 1.121 against 1.112).

**The statistic.** A first form divided each rep's deviation by its own SE,
T = Σ ((r − r̄)/se)². The SE varies between reps, and 1/se² averages above
1/mean(se²), so that form reads high: over the cells with an SE in every rep its
median was 1.112 at 3,000 individuals where decision 9's is 1.065
(`inheritance_calibration`), and 1.017 against 1.008 at 60,000
(`se_calibration`).

**Cost.** Analyze on rep 1, one thread, medians of interleaved runs of the
commit before this change and after it (clock unclamped; 1-minute load 2.0
when the first pair started):

| scenario | individuals | runs each | wall before → after | max RSS before → after |
|---|---|---|---|---|
| `se_cal_lam05_K10` | 60,000 | 7 | 1.00 → 1.41 s (1.42×) | 386 → 454 MB (1.18×) |
| `bench500K` | 500,000 | 5 | 2.27 → 5.08 s (2.24×) | 602 → 1,002 MB (1.67×) |
| `bench5M` | 5,000,000 | 3 | 22.13 → 31.56 s (1.43×) | 1,899 → 2,315 MB (1.22×) |

At `bench5M` the first pass is refused for memory, so the added 9.4 s buy no
SE. With a 64 GiB budget and every core, on a busy host, its two passes took
31.0 s and 28.4 s, and the process peaked at 6,422 MB.

## Rejected alternatives

- **`r` from pg-phenotype's passes.** The same values, at a pass's cost even
  where no SE comes back. A first build did this.
- **The clustered SE beside the single-entry `r`.** The SE is the sandwich
  of the double-entry fit; for a cross-trait symmetric entry the two differ
  by a fraction of an SE.
- **No per-rep step** (ADR 0028 §9 as written). `simace validate` would
  need a second way to find a rep's cells, to tell whether they are current,
  and to bind them to a build.
- **Each rep's deviation over its own SE.** It reads high when the SE
  varies between reps (Evidence, The statistic).
- **Scoring every cell that reports an SE.** Whether a sparse cell reports
  one depends on its own draw, and the reps left spread too little
  (Evidence: 0.824 under 1 expected pair).
- **A wider acceptance band than the χ² quantiles.** The test would no
  longer have a designed false-positive rate.
- **A minimum sample of 7,500**, the smallest size at which every scenario
  median was within 5%. A correct folder at 7,500 to 30,000 failed it.
- **A larger memory budget, or none.** `bench5M`'s passes add about 4.4 GB
  to a process that otherwise peaks near 2 GB (Evidence, Cost).

## Consequences

- `report.yaml` changes without a schema bump: `se` in the four sections,
  and `r` for the symmetric categories. It takes a minor version (ADR 0023).
- Acceptance on 2026-12-16, with every registered test:
  - `se_calibration`: folder verdict pass, 576 tests at α = 8.68e-05 each
    over 600 reps. `tetrachoric_se` has 334 scenario cells (0.751 to 1.371,
    median 1.010) and 70 pooled cells (0.950 to 1.099, median 1.018), with
    an SE in every applicable rep. Two of the six scenario verdicts fail, on
    one cell each: `se_cal_lam3_K10` `female_trait2_1C` (0.751 against a
    lower bound of 0.762 at α = 5.38e-04) and `se_cal_lam3_K02`
    `gen3_trait1_1C` (1.246 against an upper bound of 1.241 at
    α = 8.93e-04). A scenario's verdict is its own 5% family, so a folder of
    six correct scenarios shows at least one such failure about 26% of the
    time (ADR 0028 §6).
  - `onset_tau`: folder and all five scenario verdicts pass, 785 tests at
    α = 6.37e-05 each over 500 reps; 380 scenario cells (0.814 to 1.191,
    median 1.004) and 81 pooled cells (0.936 to 1.101, median 1.002).
  - `inheritance_calibration` (3,000 individuals): the test leaves every
    scenario; the folder verdict passes on the other tests, 364 tests at
    α = 1.37e-04 each over 700 reps.
- **Below 60,000 individuals the SE is reported and not tested.** It is far
  closer than the every-pair SE: over `inheritance_calibration`'s pooled
  sections, at 3,000 individuals, the pooled cells' median ratio is 1.065
  against 1.304. But the scenario medians there run from 0.984 to 1.091
  (Evidence, Sample size), and single scenario cells reach 1.32.
- The test's power is that of a χ²: at the acceptance folders' α a 100-rep
  scenario cell fails outside about 0.73 to 1.29, and a cell pooled over 600
  reps outside 0.89 to 1.12. A shortfall of a few percent, which the pooled
  medians above 1 suggest, passes.
- The within-person SE is not tested. On the 600 `se_calibration` reps
  `scripts/se_calibration.py`, before its deletion, measured the SD of `r` at
  0.98 to 1.16 times the mean `same_person` SE (median 1.12 over the six
  scenarios).
- By-sex cells read the sample's prevalence, since the report has none by
  sex; with a sex effect on prevalence their expected concordant count is
  approximate.
- Every scenario's verdict family at 60,000 individuals or more grows by
  this test's cells, which lowers each test's α.
- fitACE is unchanged. Its `falconer.py` SEs and the `tetrachoric` and
  `cross_trait_tetrachoric` sections of its observed-binary stats still
  count every pair once; moving them to the clustered SE is fitACE work, and
  lets decision 6's functions go.
- **Cost.** Analyze takes 1.4 to 2.2 times as long and 1.2 to 1.7 times the
  memory (Evidence). At `bench5M` it pays for a refused pass. Open: accept
  it, add a per-scenario switch that skips the passes, or wait for a cheaper
  refusal in pg-phenotype.
