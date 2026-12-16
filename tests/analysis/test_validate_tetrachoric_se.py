"""The tetrachoric SE calibrated test: its cells from report.yaml and its rule across reps (ADR 0037)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import yaml
from scipy import stats

from simace.analysis.validate.calibrated import RepInputs
from simace.analysis.validate.on_demand import ON_DEMAND_CHECKS
from simace.analysis.validate.tetrachoric_se import MIN_EXPECTED_CONCORDANT, MIN_SAMPLE, run_tetrachoric_se
from simace.analysis.validate.verdict import SeCalibration, SpreadOverSe, decide, folder_family, scenario_family

TEST = ON_DEMAND_CHECKS["tetrachoric_se"]
CODES = ("MZ", "FS")


def _entry(r: float | None, se: float | None, n_pairs: int, **extra: float) -> dict:
    return {"r": r, "se": se, "n_pairs": n_pairs, **extra}


def _report(
    tmp_path,
    *,
    fs=(0.3, 0.02, 4000),
    mz=(0.6, 0.2, 40),
    k1=0.1,
    k2=0.2,
    k_gen5=0.02,
    n_sample=60_000,
    pairwise_se="clustered",
):
    """A report whose pairwise sections hold MZ and FS: FS well filled, MZ sparse."""

    def by_code(**extra: float) -> dict:
        return {"MZ": _entry(*mz, **extra), "FS": _entry(*fs, **extra)}

    sample = {
        "prevalence": {
            "trait1": k1,
            "trait2": k2,
            "by_generation": {4: {"trait1": k1, "trait2": k2}, 5: {"trait1": k_gen5, "trait2": k_gen5}},
        },
        "tetrachoric": {"trait1": by_code(), "trait2": by_code()},
        "tetrachoric_by_generation": {
            f"gen{g}": {"trait1": by_code(liability_r=0.4), "trait2": by_code(liability_r=0.4)} for g in (4, 5)
        },
        "tetrachoric_by_sex": {
            sex: {"trait1": by_code(liability_r=0.4), "trait2": by_code(liability_r=0.4)} for sex in ("female", "male")
        },
        "cross_trait_tetrachoric": {
            "same_person": {"r": 0.1, "se": 0.01, "n": 9000},
            "same_person_by_generation": {},
            "cross_person": by_code(),
        },
    }
    if pairwise_se is not None:
        sample["cross_trait_tetrachoric"]["pairwise_se"] = pairwise_se
    path = tmp_path / "report.yaml"
    scopes = {"analysis_sample": {"n_individuals": n_sample}}
    path.write_text(yaml.safe_dump({"scopes": scopes, "observed": {"analysis_sample": sample}}))
    return RepInputs(tmp_path / "pedigree.parquet", path, seed=1, phenotype={})


def test_every_pairwise_entry_becomes_a_cell_and_the_within_person_ones_do_not(tmp_path) -> None:
    cells = run_tetrachoric_se(_report(tmp_path))["cells"]
    want = {f"trait{t}_{c}" for t in (1, 2) for c in CODES}
    want |= {f"gen{g}_trait{t}_{c}" for g in (4, 5) for t in (1, 2) for c in CODES}
    want |= {f"{sex}_trait{t}_{c}" for sex in ("female", "male") for t in (1, 2) for c in CODES}
    want |= {f"cross_{c}" for c in CODES}
    assert set(cells) == want


def test_a_scored_cell_copies_r_and_se_and_has_no_z(tmp_path) -> None:
    section = run_tetrachoric_se(_report(tmp_path))
    cell = section["cells"]["trait1_FS"]
    assert cell == {
        "status": "scored",
        "observed": 0.3,
        "se": 0.02,
        "n_pairs": 4000,
        "expected_concordant": pytest.approx(4000 * 0.1 * 0.1),
    }
    assert section["scope"] == "analysis_sample"
    scored = sum(c["status"] == "scored" for c in section["cells"].values())
    assert section["summary"] == {"n_scored": scored, "max_abs_z": None, "z_bound": None}


def test_expected_concordant_pairs_use_the_cells_own_prevalences(tmp_path) -> None:
    cells = run_tetrachoric_se(_report(tmp_path))["cells"]
    assert cells["trait2_FS"]["expected_concordant"] == pytest.approx(4000 * 0.2 * 0.2)
    assert cells["cross_FS"]["expected_concordant"] == pytest.approx(4000 * 0.1 * 0.2)
    # A generation's cell reads that generation's prevalence; a sex's reads the sample's.
    assert cells["gen5_trait1_FS"]["expected_concordant"] == pytest.approx(4000 * 0.02 * 0.02)
    assert cells["male_trait1_FS"]["expected_concordant"] == pytest.approx(4000 * 0.1 * 0.1)


def test_a_sparse_cell_is_not_applicable_whatever_it_reports(tmp_path) -> None:
    cells = run_tetrachoric_se(_report(tmp_path))["cells"]
    # 40 MZ pairs at prevalence 0.1 expect 0.4 concordant affected pairs.
    assert cells["trait1_MZ"]["status"] == "not_applicable"
    assert (cells["trait1_MZ"]["observed"], cells["trait1_MZ"]["se"]) == (0.6, 0.2)
    assert cells["trait1_MZ"]["expected_concordant"] < MIN_EXPECTED_CONCORDANT
    assert "expected concordant" in cells["trait1_MZ"]["reason"]
    # 4000 FS pairs at the last generation's prevalence 0.02 expect 1.6, and under 20 is not applicable either.
    assert MIN_EXPECTED_CONCORDANT == 20
    assert cells["gen5_trait1_FS"]["status"] == "not_applicable"
    assert cells["gen4_trait1_FS"]["status"] == "scored"


@pytest.mark.parametrize(("fs", "missing"), [((0.3, None, 4000), "se"), ((None, None, 4000), "r")])
def test_an_applicable_cell_without_an_estimate_is_information(tmp_path, fs, missing) -> None:
    cell = run_tetrachoric_se(_report(tmp_path, fs=fs))["cells"]["trait1_FS"]
    assert cell["status"] == "information"
    assert cell["reason"] == f"report.yaml has no {missing}"


def test_a_small_sample_leaves_the_whole_test_not_applicable(tmp_path) -> None:
    # Below the acceptance's sample size the SE reads low in some cells (ADR 0037), so the rep scores nothing.
    section = run_tetrachoric_se(_report(tmp_path, n_sample=3000))
    assert section["not_applicable"] == f"analysis sample of 3000 individuals < {MIN_SAMPLE}"
    assert {cell["status"] for cell in section["cells"].values()} == {"not_applicable"}
    assert section["cells"]["trait1_FS"]["reason"] == section["not_applicable"]
    assert section["cells"]["trait1_FS"]["observed"] == 0.3
    assert section["summary"]["n_scored"] == 0
    assert "not_applicable" not in run_tetrachoric_se(_report(tmp_path, n_sample=MIN_SAMPLE))


@pytest.mark.parametrize(
    ("pairwise_se", "reason"),
    [
        # A report from before the clustered SE holds the every-pair SE: testing it would fail a correct rep.
        (None, "report.yaml predates the clustered SE: recompute the rep"),
        # Analyze's SE pass was refused for memory: every se is null, which is not missing coverage.
        ("none", "report.yaml has no clustered SE: the SE pass did not fit its memory budget"),
    ],
)
def test_a_report_without_the_clustered_se_leaves_the_test_not_applicable(tmp_path, pairwise_se, reason) -> None:
    section = run_tetrachoric_se(_report(tmp_path, pairwise_se=pairwise_se))
    assert section["not_applicable"] == reason
    assert {cell["status"] for cell in section["cells"].values()} == {"not_applicable"}


def test_a_report_without_a_generation_section_still_validates(tmp_path) -> None:
    """A sample with one generation has no by-generation table, and report.yaml drops an empty one."""
    inputs = _report(tmp_path)
    report = yaml.safe_load(inputs.report_path.read_text())
    del report["observed"]["analysis_sample"]["tetrachoric_by_generation"]
    inputs.report_path.write_text(yaml.safe_dump(report))
    cells = run_tetrachoric_se(inputs)["cells"]
    assert cells["trait1_FS"]["status"] == "scored"
    assert not [name for name in cells if name.startswith("gen")]


def test_registry_entry() -> None:
    assert isinstance(TEST.rule, SeCalibration)
    assert TEST.min_reps == TEST.rule.min_cell_reps == 20
    # The cells have no z, so `simace gather` gets no z column and the z page no panel.
    assert TEST.cell_names == ()
    assert not TEST.own_page


# --- the rule across reps ---------------------------------------------------


def test_spread_over_se_is_the_chi_square_of_the_variance_over_the_mean_squared_se() -> None:
    # Var(r) = 0.05/3 and mean(se²) = 0.025, so T = 3 · (0.05/3)/0.025 = 2 on 3 degrees of freedom.
    estimate, se = np.array([0.1, 0.3, 0.2, 0.4]), np.array([0.1, 0.1, 0.2, 0.2])
    passed, record = SpreadOverSe(((estimate, se),)).decide(0.05)
    lo, hi = stats.chi2.ppf([0.025, 0.975], 3)
    assert record == {
        "n": 4,
        "sd": pytest.approx(math.sqrt(2 / 3)),
        "lo": pytest.approx(math.sqrt(lo / 3)),
        "hi": pytest.approx(math.sqrt(hi / 3)),
        "passed": True,
    }
    assert passed is True


def test_an_se_that_varies_between_reps_does_not_inflate_the_statistic() -> None:
    # The SE is right on average (E[se²] = Var(r)) but noisy, as at small N. Dividing each
    # rep's deviation by its own SE would read 1.1; the mean squared SE reads 1.
    rng = np.random.default_rng(0)
    estimate = 0.02 * rng.standard_normal(20_000)
    se = 0.02 * np.sqrt(rng.gamma(shape=10, scale=1 / 10, size=20_000))
    _, record = SpreadOverSe(((estimate, se),)).decide(0.05)
    assert record["sd"] == pytest.approx(1.0, abs=0.02)
    assert math.sqrt(float(((estimate / se) ** 2).mean())) > 1.04


def test_spread_over_se_pools_groups_about_their_own_means() -> None:
    # Two scenarios with different correlations: the shift between them is not spread.
    a = (np.array([0.10, 0.12, 0.08]), np.full(3, 0.02))
    b = (np.array([0.50, 0.52, 0.48]), np.full(3, 0.02))
    _, record = SpreadOverSe((a, b)).decide(0.05)
    assert record["n"] == 6
    assert record["sd"] == pytest.approx(math.sqrt(4 * (0.02 / 0.02) ** 2 / 4))


def test_spread_over_se_needs_a_degree_of_freedom() -> None:
    one = (np.array([0.3]), np.array([0.1]))
    assert SpreadOverSe((one,)).decide(0.05) == (False, {"n": 1, "sd": None, "lo": None, "hi": None, "passed": False})


def _sections(
    n: int, sd: float, se: float, seed: int, *, applicable: int | None = None, missing: int = 0
) -> list[dict]:
    """*n* reps of one cell ``c``: r drawn with spread *sd*, reported with *se*."""
    rng = np.random.default_rng(seed)
    applicable = n if applicable is None else applicable
    out = []
    for i, r in enumerate(0.3 + sd * rng.standard_normal(n)):
        if i >= applicable:
            cell = {"status": "not_applicable", "reason": "sparse"}
        elif i < missing:
            cell = {"status": "information", "reason": "report.yaml has no se"}
        else:
            cell = {"status": "scored", "observed": float(r), "se": se}
        out.append({"cells": {"c": cell}, "summary": {"n_scored": 1, "max_abs_z": None, "z_bound": None}})
    return out


def _decide(sections: list[dict]) -> dict:
    return decide(scenario_family({"tetrachoric_se": sections}, {"tetrachoric_se": TEST}))


def test_a_calibrated_se_passes_with_one_counted_test_per_cell() -> None:
    # One test at alpha 0.05; seed 1's draw is in its lower tail (SD 0.856 against 0.861).
    decided = _decide(_sections(100, sd=0.02, se=0.02, seed=3))
    assert decided["verdict"] == "pass"
    assert decided["n_tests"] == 1
    cell = decided["tests"]["tetrachoric_se"]["cells"]["c"]
    assert set(cell) == {"coverage", "sd_z"}
    assert cell["sd_z"]["sd"] == pytest.approx(1.0, abs=0.2)


@pytest.mark.parametrize(("se", "side"), [(0.02 / 1.4, "too small"), (0.02 * 1.6, "too large")])
def test_an_se_off_by_the_55_gap_or_more_fails(se, side) -> None:
    # Issue #55's every-pair SE was up to 1.39 times too small.
    decided = _decide(_sections(100, sd=0.02, se=se, seed=2))
    assert decided["verdict"] == "fail", side
    record = decided["tests"]["tetrachoric_se"]["cells"]["c"]["sd_z"]
    assert (record["sd"] > record["hi"]) is (side == "too small")


def test_reps_without_an_se_count_against_coverage() -> None:
    decided = _decide(_sections(100, sd=0.02, se=0.02, seed=3, missing=10))
    cell = decided["tests"]["tetrachoric_se"]["cells"]["c"]
    assert cell["coverage"] == {"scored": 90, "reps": 100, "share": 0.9, "passed": False}
    assert decided["verdict"] == "fail"


def test_a_cell_applicable_in_too_few_reps_is_left_out() -> None:
    # Applicable in 19 of 100 reps: below the 20 the rule asks of a cell. With no other cell the
    # scenario is insufficient, not passed: the cell would apply in enough of 200 reps.
    decided = _decide(_sections(100, sd=0.02, se=0.02, seed=4, applicable=19))
    assert decided["n_tests"] == 0
    assert decided["verdict"] == "insufficient"
    assert decided["tests"]["tetrachoric_se"] == {"insufficient": "no cell applies in 20 rep(s); the most is 19"}


def test_a_scenario_in_which_no_cell_ever_applies_leaves_the_verdict_family() -> None:
    decided = _decide(_sections(100, sd=0.02, se=0.02, seed=4, applicable=0))
    assert decided["n_tests"] == 0
    assert "tests" not in decided


def test_a_scenario_of_small_samples_leaves_the_verdict_family() -> None:
    sections = [
        {**s, "not_applicable": "analysis sample of 3000 individuals < 60000"}
        for s in _sections(30, 0.02, 0.02, 9, applicable=0)
    ]
    decided = _decide(sections)
    assert decided["n_tests"] == 0
    assert "tests" not in decided


def test_a_cell_applicable_in_part_of_the_reps_is_tested_on_those() -> None:
    decided = _decide(_sections(100, sd=0.02, se=0.02, seed=5, applicable=60))
    cell = decided["tests"]["tetrachoric_se"]["cells"]["c"]
    assert cell["coverage"]["reps"] == 60
    assert cell["sd_z"]["n"] == 60


def test_a_folder_pools_each_scenario_about_its_own_mean() -> None:
    by_scenario = {
        "a": {"tetrachoric_se": _sections(100, sd=0.02, se=0.02, seed=6)},
        "b": {"tetrachoric_se": _sections(100, sd=0.03, se=0.03, seed=7)},
    }
    decided = decide(folder_family(by_scenario, {"tetrachoric_se": TEST}))
    assert decided["verdict"] == "pass"
    assert decided["n_tests"] == 3
    assert decided["pooled"]["tetrachoric_se"]["cells"]["c"]["sd_z"]["n"] == 200
