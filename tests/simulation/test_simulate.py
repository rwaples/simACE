"""Unit tests for simace.simulate functions."""

from functools import partial

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal
from scipy import stats
from scipy.spatial import cKDTree

import simace.simulation.mating as mating_mod
import simace.simulation.simulate as simulate_mod
from simace.simulation.mating import (
    _assortative_pair_partners,
    _dedup_matings,
    _mating_standard,
    _mating_wf,
    _nearest_lowest_row,
    balance_mating_slots,
    draw_mating_counts,
    pair_partners,
    place_twins,
)
from simace.simulation.pairing_kernels import _find_duplicate_pairs, _kd_match_python, _metropolis_full_python
from simace.simulation.params import resolve_per_gen_param
from simace.simulation.reproduce import generate_correlated_components, generate_mendelian_noise
from simace.simulation.simulate import run_simulation

# ---------------------------------------------------------------------------
# generate_correlated_components
# ---------------------------------------------------------------------------


class TestGenerateCorrelatedComponents:
    def test_output_shapes(self, rng):
        c1, c2 = generate_correlated_components(rng, 500, 1.0, 1.0, 0.5)
        assert c1.shape == (500,)
        assert c2.shape == (500,)

    def test_zero_sd_gives_zeros(self, rng):
        c1, c2 = generate_correlated_components(rng, 100, 0.0, 0.0, 0.0)
        np.testing.assert_array_equal(c1, 0.0)
        np.testing.assert_array_equal(c2, 0.0)

    def test_negative_sd_raises(self, rng):
        with pytest.raises(ValueError, match="non-negative"):
            generate_correlated_components(rng, 100, -1.0, 1.0, 0.0)

    def test_correlation_out_of_range_raises(self, rng):
        with pytest.raises(ValueError, match="Correlation"):
            generate_correlated_components(rng, 100, 1.0, 1.0, 1.5)

    def test_mean_near_zero(self, rng):
        c1, c2 = generate_correlated_components(rng, 10000, 1.0, 1.0, 0.5)
        assert abs(c1.mean()) < 0.1
        assert abs(c2.mean()) < 0.1

    def test_sd_matches_input(self, rng):
        sd1, sd2 = 0.7, 1.3
        c1, c2 = generate_correlated_components(rng, 50000, sd1, sd2, 0.0)
        assert abs(c1.std() - sd1) < 0.05
        assert abs(c2.std() - sd2) < 0.05

    def test_correlation_matches_input(self, rng):
        c1, c2 = generate_correlated_components(rng, 50000, 1.0, 1.0, 0.6)
        observed = np.corrcoef(c1, c2)[0, 1]
        assert abs(observed - 0.6) < 0.05


# ---------------------------------------------------------------------------
# generate_mendelian_noise
# ---------------------------------------------------------------------------


class TestGenerateMendelianNoise:
    def test_output_shapes(self, rng):
        n1, n2 = generate_mendelian_noise(rng, 500, 1.0, 1.0, 0.5)
        assert n1.shape == (500,)
        assert n2.shape == (500,)

    def test_variance_is_half_parental(self, rng):
        """Mendelian noise sd = sd_A / sqrt(2), so var = A/2."""
        sd_A = 0.8
        n1, n2 = generate_mendelian_noise(rng, 50000, sd_A, sd_A, 0.0)
        expected_var = sd_A**2 / 2
        assert abs(n1.var() - expected_var) < 0.02
        assert abs(n2.var() - expected_var) < 0.02


# ---------------------------------------------------------------------------
# draw_mating_counts
# ---------------------------------------------------------------------------


class TestDrawMatingCounts:
    def test_mean_near_expected(self, rng):
        """ZTP(0.5) mean = lambda / (1 - e^{-lambda}) = 0.5 / (1 - e^{-0.5}) ~ 1.27."""
        counts = draw_mating_counts(rng, 50000, 0.5)
        expected = 0.5 / (1 - np.exp(-0.5))
        assert abs(counts.mean() - expected) < 0.05

    def test_high_lambda(self, rng):
        counts = draw_mating_counts(rng, 1000, 3.0)
        assert np.all(counts >= 1)
        assert counts.mean() > 2.5


# ---------------------------------------------------------------------------
# balance_mating_slots
# ---------------------------------------------------------------------------


class TestBalanceMatingSlots:
    def test_totals_match(self, rng):
        mc = np.array([2, 3, 1])
        fc = np.array([1, 1, 1, 1])
        bm, bf = balance_mating_slots(rng, mc, fc)
        assert bm.sum() == bf.sum()

    def test_no_trim_needed(self, rng):
        mc = np.array([2, 2])
        fc = np.array([1, 1, 1, 1])
        bm, bf = balance_mating_slots(rng, mc, fc)
        assert bm.sum() == bf.sum() == 4


# ---------------------------------------------------------------------------
# pair_partners
# ---------------------------------------------------------------------------


class TestPairPartners:
    def test_shape(self, rng):
        males = np.array([0, 1, 2])
        females = np.array([3, 4, 5])
        mc = np.array([1, 1, 1])
        fc = np.array([1, 1, 1])
        pairs = pair_partners(rng, males, mc, females, fc)
        assert pairs.shape == (3, 2)

    def test_mothers_from_females(self, rng):
        males = np.array([10, 11])
        females = np.array([20, 21])
        mc = np.array([2, 1])
        fc = np.array([1, 2])
        pairs = pair_partners(rng, males, mc, females, fc)
        assert np.all(np.isin(pairs[:, 0], females))

    def test_fathers_from_males(self, rng):
        males = np.array([10, 11])
        females = np.array([20, 21])
        mc = np.array([2, 1])
        fc = np.array([1, 2])
        pairs = pair_partners(rng, males, mc, females, fc)
        assert np.all(np.isin(pairs[:, 1], males))

    def test_dedup_breaks_when_no_non_duplicates(self, rng, monkeypatch):
        """Defensive branch: if all pairs are flagged duplicate, stop swapping."""
        monkeypatch.setattr(mating_mod, "_find_duplicate_pairs", lambda matings: np.ones(len(matings), dtype=bool))
        males = np.array([0, 1])
        females = np.array([10, 11])
        counts = np.array([1, 1])
        pairs = pair_partners(rng, males, counts, females, counts)
        assert pairs.shape == (2, 2)


class TestFindDuplicatePairs:
    def test_empty_input_returns_empty_mask(self):
        mask = _find_duplicate_pairs(np.empty((0, 2), dtype=int))
        assert mask.shape == (0,)
        assert mask.dtype == bool


class _HighestTiedRowFirst:
    """A brute-force stand-in for ``cKDTree`` that returns tied rows highest first.

    scipy leaves the order of tied neighbours to the tree's leaf layout, which
    differs between its builds (issue #103). This is the order least like the
    lowest-row rule, so code that follows the tree's order fails against it
    on every platform.
    """

    #: Squared distances within this relative margin of a query's nearest rank as equal to it.
    blur = 0.0

    def __init__(self, points):
        self.points = np.asarray(points, dtype=np.float64)

    def query(self, queries, k=1):
        d2 = ((np.asarray(queries)[:, None, :] - self.points[None, :, :]) ** 2).sum(axis=2)
        least = d2.min(axis=1, keepdims=True)
        d2 = np.where(d2 <= least * (1 + self.blur), least, d2)
        descending_row = np.broadcast_to(-np.arange(len(self.points)), d2.shape)
        rows = np.lexsort((descending_row, d2), axis=1)[:, :k]
        distances = np.sqrt(np.take_along_axis(d2, rows, axis=1))
        # Like scipy, one neighbour comes back without the neighbour axis.
        return (distances[:, 0], rows[:, 0]) if k == 1 else (distances, rows)


class _NearTiesHighestRowFirst(_HighestTiedRowFirst):
    """A tree whose arithmetic cannot tell a distance from one a few rounding steps longer."""

    blur = 1e-13


def _tied_points(rng, n):
    """``n`` points on a 4 x 4 integer grid: repeated points, and distinct points at equal distances."""
    return rng.integers(0, 4, size=(n, 2)).astype(np.float64)


class TestDedupTies:
    """The dedup partner among tied nearest rows is the lowest row, whatever order the tree returns (issue #103)."""

    # One point; every one of 3 points tied; a tie past the first ask of 8 neighbours; one past the second, of 16.
    @pytest.mark.parametrize(("n", "least_tied"), [(1, 1), (3, 3), (40, 9), (400, 17)])
    @pytest.mark.parametrize("tree_class", [cKDTree, _HighestTiedRowFirst])
    def test_nearest_lowest_row_is_the_first_minimum(self, n, least_tied, tree_class):
        rng = np.random.default_rng(n)
        points = _tied_points(rng, n)
        # On the grid, and on its half steps, where up to four grid points are equally near.
        queries = rng.integers(0, 8, size=(50, 2)) / 2
        d2 = ((queries[:, None, :] - points[None, :, :]) ** 2).sum(axis=2)
        assert (d2 == d2.min(axis=1, keepdims=True)).sum(axis=1).max() >= least_tied, "the points tie too little"

        nearest = _nearest_lowest_row(tree_class(points), points, queries)

        np.testing.assert_array_equal(nearest, d2.argmin(axis=1))

    def test_nearest_lowest_row_asks_again_when_the_tree_cannot_rank_the_candidates(self):
        """Six rows at the nearest point, then five at one a rounding step farther, which this tree ranks first.

        Its 8 candidates leave out rows 0 to 2, and not all 8 tie, so asking
        again only on an exact tie would answer row 3.
        """
        farther = np.nextafter(1.0, 2.0)
        points = np.array([[1.0, 0.0]] * 6 + [[farther, 0.0]] * 5)
        queries = np.zeros((1, 2))
        tree = _NearTiesHighestRowFirst(points)
        assert sorted(tree.query(queries, k=8)[1][0]) == [3, 4, 5, 6, 7, 8, 9, 10]

        assert _nearest_lowest_row(tree, points, queries).tolist() == [0]

    def test_dedup_gives_one_pairing_for_any_tie_order(self):
        rng = np.random.default_rng(103)
        # Six women with four slots each, so a woman's slots share a liability point; 24 matings over 36 couples.
        liab1_f = np.repeat(rng.standard_normal(6), 4)
        liab2_f = np.repeat(rng.standard_normal(6), 4)
        matings = np.column_stack([rng.integers(0, 6, 24), rng.integers(6, 12, 24)])
        assert _find_duplicate_pairs(matings).any()

        results = []
        for tree_class in (cKDTree, _HighestTiedRowFirst):
            swapped = matings.copy()
            counts = _dedup_matings(swapped, liab1_f, liab2_f, tree_class)
            results.append((swapped, counts))

        assert results[0][1] == results[1][1]
        np.testing.assert_array_equal(results[0][0], results[1][0])
        assert not np.array_equal(results[0][0], matings), "dedup swapped nothing, so the test compares nothing"


class TestMetropolisHelpers:
    """Directly exercise accept/reject branches in the Python fallback helpers."""

    @staticmethod
    def _full_inputs():
        return dict(
            fz=np.array([[1.0, 0.0], [0.0, 0.0]]),
            mz=np.array([[0.0, 0.0], [1.0, 0.0]]),
            fathers=np.array([10, 11]),
            female_group=np.array([0, 1]),
            rows_ptr=np.array([0, 1, 2]),
            rows=np.array([0, 1]),
            S1=0.0,
            S2=0.0,
            S12=0.0,
            S21=0.0,
            T2=0.0,
            T12=0.0,
            T21=0.0,
            M=2,
            max_proposals=1,
            seed=123,
        )

    def test_metropolis_full_breaks_when_already_within_tolerance(self):
        result = _metropolis_full_python(**self._full_inputs(), T1=0.0, tol=1.0)
        assert result[-1] == 0

    def test_metropolis_full_accepts_improving_swap(self):
        values = self._full_inputs()
        result = _metropolis_full_python(**values, T1=10.0, tol=0.0)
        assert result[0] == 1.0
        assert result[-1] == 1

    def test_metropolis_full_rejects_worsening_swap(self):
        values = self._full_inputs()
        result = _metropolis_full_python(**values, T1=0.1, tol=0.0)
        assert result[0] == 0.0
        assert result[-1] == 1


class TestKdMatch:
    """``_kd_match_python``: a one-to-one pairing of same-rank cells."""

    def test_identical_sets_match_each_point_to_itself(self, rng):
        pts = rng.standard_normal((257, 2))
        np.testing.assert_array_equal(_kd_match_python(pts, pts.copy()), np.arange(257))

    def test_returns_permutation_of_shuffled_copy(self, rng):
        pts = rng.standard_normal((300, 2))
        shuffle = rng.permutation(300)
        perm = _kd_match_python(pts, pts[shuffle])
        np.testing.assert_array_equal(shuffle[perm], np.arange(300))

    def test_matched_points_are_close(self, rng):
        target = rng.standard_normal((4096, 2))
        males = rng.standard_normal((4096, 2))
        perm = _kd_match_python(target, males)
        assert np.array_equal(np.sort(perm), np.arange(4096))
        # Unmatched independent draws sit sqrt(2)*sqrt(2) = 2 apart on average.
        assert np.median(np.linalg.norm(target - males[perm], axis=1)) < 0.15


# ---------------------------------------------------------------------------
# place_twins
# ---------------------------------------------------------------------------


class TestPlaceTwins:
    def test_counts_sum_to_n_and_twins_share_a_couple(self, rng):
        counts, firsts = place_twins(rng, 300, 1000, 0.2)
        assert counts.sum() == 1000
        couple_of = np.repeat(np.arange(300), counts)
        assert np.all(couple_of[firsts] == couple_of[firsts + 1])
        assert np.all(np.diff(firsts) >= 2)

    def test_no_twins_p_zero(self, rng):
        counts, firsts = place_twins(rng, 10, 100, 0.0)
        assert counts.sum() == 100
        assert firsts.size == 0

    def test_dtype(self, rng):
        assert place_twins(rng, 5, 20, 0.5)[1].dtype == np.int64

    def test_mz_pairs_per_birth_is_p(self):
        """K / (N - K) has mean p; at N = 10^6 its SE is about 6.3e-5."""
        p, N = 0.004, 1_000_000
        _, firsts = place_twins(np.random.default_rng(3), 600_000, N, p)
        assert len(firsts) / (N - len(firsts)) == pytest.approx(p, abs=4e-4)

    def test_pairs_are_births_drawn_uniformly(self):
        """Twin births fall on any birth, not only a family's first."""
        counts, firsts = place_twins(np.random.default_rng(4), 2000, 20_000, 0.3)
        block_start = np.r_[0, np.cumsum(counts)[:-1]]
        couple = np.repeat(np.arange(2000), counts)[firsts]
        offset = firsts - block_start[couple]
        assert np.any(offset >= 2)
        assert np.bincount(couple, minlength=2000).max() >= 2


# ---------------------------------------------------------------------------
# mating (orchestrator)
# ---------------------------------------------------------------------------


class TestMating:
    def test_output_shapes(self, rng):
        sex = rng.binomial(n=1, p=0.5, size=1000)
        parents, twins, household_ids, _ = _mating_standard(rng, sex, 0.5, 0.02)
        assert parents.shape == (1000, 2)
        assert household_ids.shape == (1000,)
        assert twins.ndim == 2
        if len(twins) > 0:
            assert twins.shape[1] == 2

    def test_no_twins_when_p_zero(self, rng):
        sex = rng.binomial(n=1, p=0.5, size=1000)
        _, twins, _, _ = _mating_standard(rng, sex, 0.5, 0.0)
        assert len(twins) == 0

    @pytest.mark.parametrize(("assort1", "assort2"), [(0.0, 0.0), (0.4, 0.0), (0.4, 0.3)])
    def test_children_are_grouped_by_couple_in_mother_order(self, rng, assort1, assort2):
        sex = rng.binomial(n=1, p=0.5, size=4000)
        pheno = rng.standard_normal((4000, 6))
        parents, _, _, _ = _mating_standard(
            rng, sex, 0.5, 0.02, pheno=pheno, assort1=assort1, assort2=assort2, rho_w=0.1
        )
        assert np.all(np.diff(parents[:, 0]) >= 0)
        new_couple = np.r_[True, np.any(parents[1:] != parents[:-1], axis=1)]
        assert new_couple.sum() == len(np.unique(parents, axis=0))

    def test_twins_are_consecutive_births_anywhere_in_the_family(self, rng):
        """Issue #78: a couple's MZ pair need not be its first two children, and it can have several."""
        sex = rng.binomial(n=1, p=0.5, size=4000)
        parents, twins, _, _ = _mating_standard(rng, sex, 1.5, 0.5)
        assert np.all(twins[:, 1] == twins[:, 0] + 1)
        assert np.all(parents[twins[:, 0]] == parents[twins[:, 1]])
        assert len(np.unique(twins)) == twins.size
        block_start = np.r_[True, np.any(parents[1:] != parents[:-1], axis=1)]
        assert not np.all(block_start[twins[:, 0]])
        _, pairs_per_couple = np.unique(parents[twins[:, 0]], axis=0, return_counts=True)
        assert pairs_per_couple.max() >= 2


# ---------------------------------------------------------------------------
# reproduce
# ---------------------------------------------------------------------------


class TestReproduce:
    def test_output_shapes(self, founders_and_offspring):
        d = founders_and_offspring
        assert d["offspring"].shape[1] == 6  # A1, C1, E1, A2, C2, E2
        assert d["offspring"].shape[0] == len(d["parents"])
        assert d["sex_offspring"].shape[0] == len(d["parents"])

    def test_sex_binary(self, founders_and_offspring):
        sex = founders_and_offspring["sex_offspring"]
        assert set(np.unique(sex)).issubset({0, 1})

    def test_mz_twins_share_A(self, founders_and_offspring):
        d = founders_and_offspring
        twins = d["twins"]
        if len(twins) > 0:
            for t1, t2 in twins:
                np.testing.assert_equal(d["offspring"][t1, 0], d["offspring"][t2, 0])  # A1
                np.testing.assert_equal(d["offspring"][t1, 3], d["offspring"][t2, 3])  # A2

    def test_mz_twins_share_sex(self, founders_and_offspring):
        d = founders_and_offspring
        twins = d["twins"]
        if len(twins) > 0:
            for t1, t2 in twins:
                assert d["sex_offspring"][t1] == d["sex_offspring"][t2]

    def test_siblings_share_C(self, founders_and_offspring):
        d = founders_and_offspring
        hh = d["household_ids"]
        offspring = d["offspring"]
        for hh_id in np.unique(hh)[:50]:  # check first 50 households
            mask = hh == hh_id
            c1_vals = offspring[mask, 1]
            c2_vals = offspring[mask, 4]
            assert np.all(c1_vals == c1_vals[0])
            assert np.all(c2_vals == c2_vals[0])

    def test_E_differs_between_siblings(self, founders_and_offspring):
        """E should be independently drawn — siblings should NOT share E values."""
        d = founders_and_offspring
        hh = d["household_ids"]
        offspring = d["offspring"]
        found_diff = False
        for hh_id in np.unique(hh):
            mask = hh == hh_id
            if mask.sum() >= 2:
                e1_vals = offspring[mask, 2]
                if e1_vals[0] != e1_vals[1]:
                    found_diff = True
                    break
        assert found_diff, "Expected at least some siblings with different E values"


# ---------------------------------------------------------------------------
# run_simulation
# ---------------------------------------------------------------------------


class TestRunSimulation:
    def test_deterministic_with_same_seed(self, default_params):
        ped1 = run_simulation(**default_params).pedigree
        ped2 = run_simulation(**default_params).pedigree
        assert_frame_equal(ped1, ped2)

    def test_different_seeds_differ(self, default_params):
        p1 = {**default_params, "seed": 1}
        p2 = {**default_params, "seed": 2}
        ped1 = run_simulation(**p1).pedigree
        ped2 = run_simulation(**p2).pedigree
        assert not ped1["A1"].equals(ped2["A1"])

    # --- Validation error tests ---

    def test_negative_A_raises(self, default_params):
        with pytest.raises(ValueError, match="must be a non-negative scalar"):
            run_simulation(**{**default_params, "A1": -0.1})

    def test_negative_E_raises(self, default_params):
        with pytest.raises(ValueError, match="E1 must be >= 0"):
            run_simulation(**{**default_params, "E1": -0.1})

    def test_negative_N_raises(self, default_params):
        with pytest.raises(ValueError, match="N must be a positive integer"):
            run_simulation(**{**default_params, "N": -10})

    def test_zero_mating_lambda_raises(self, default_params):
        with pytest.raises(ValueError, match="mating_lambda must be > 0"):
            run_simulation(**{**default_params, "mating_lambda": 0})

    def test_G_sim_less_than_G_ped_raises(self, default_params):
        with pytest.raises(ValueError, match=r"G_sim .* must be >= G_ped"):
            run_simulation(**{**default_params, "G_sim": 1, "G_ped": 3})

    def test_total_pedigree_size_int32_limit_raises(self, default_params, monkeypatch):
        class TinyIntInfo:
            max = 10

        monkeypatch.setattr(simulate_mod.np, "iinfo", lambda _dtype: TinyIntInfo())
        with pytest.raises(ValueError, match="exceeds int32 max"):
            run_simulation(**{**default_params, "N": 4, "G_ped": 3, "G_sim": 3})

    def test_rA_out_of_range_raises(self, default_params):
        with pytest.raises(ValueError, match=r"rA must be in \[-1, 1\]"):
            run_simulation(**{**default_params, "rA": 1.5})

    def test_rE_out_of_range_raises(self, default_params):
        with pytest.raises(ValueError, match=r"rE must be in \[-1, 1\]"):
            run_simulation(**{**default_params, "rE": 1.5})

    def test_p_mztwin_equals_one_raises(self, default_params):
        with pytest.raises(ValueError, match=r"p_mztwin must be in \[0, 1\)"):
            run_simulation(**{**default_params, "p_mztwin": 1.0})

    def test_assort_out_of_range_raises(self, default_params):
        with pytest.raises(ValueError, match=r"assort1 must be in \[-1, 1\]"):
            run_simulation(**{**default_params, "assort1": 1.5})
        with pytest.raises(ValueError, match=r"assort2 must be in \[-1, 1\]"):
            run_simulation(**{**default_params, "assort2": -1.5})

    def test_rho_w_one_raises(self, default_params):
        """Both-trait assort with perfectly correlated traits should raise."""
        with pytest.raises(ValueError, match="rho_w"):
            run_simulation(
                **{
                    **default_params,
                    "A1": 0.5,
                    "C1": 0.5,
                    "A2": 0.5,
                    "C2": 0.5,
                    "rA": 1.0,
                    "rC": 1.0,
                    "assort1": 0.3,
                    "assort2": 0.3,
                }
            )

    def test_realised_infeasibility_stops_a_later_mating_iteration(self):
        """Iteration 0 passes the configured check; cross-trait AM raises rho_w to ~0.73 by iteration 2."""
        params = dict(
            seed=42, N=4000, G_ped=3, G_sim=5, mating_lambda=0.5, p_mztwin=0.02,
            A1=0.9, C1=0.0, E1={0: 0.1, 2: 0.1}, A2=0.9, C2=0.0, E2=0.1, rA=0.6, rC=0.0, rE=0.0,
            assort_matrix=[[0.3, 0.6], [0.6, 0.3]],
        )  # fmt: skip
        with pytest.raises(ValueError, match=r"^Mating iteration 2: .*not attainable.*female 0\.7\d+, male 0\.7"):
            run_simulation(**params)


# ---------------------------------------------------------------------------
# _assortative_pair_partners
# ---------------------------------------------------------------------------


def _exact_two_trait_pop(rng, n, R_female, R_male):
    """``n`` males then ``n`` females whose two liabilities have exactly the given correlation."""

    def exact(R):
        z = rng.standard_normal((n, 2))
        z -= z.mean(axis=0)
        z = z @ np.linalg.inv(np.linalg.cholesky(z.T @ z / n)).T
        return z @ np.linalg.cholesky(np.asarray(R)).T

    pheno = np.zeros((2 * n, 6))
    pheno[:n, 0], pheno[:n, 3] = exact(R_male).T
    pheno[n:, 0], pheno[n:, 3] = exact(R_female).T
    return np.arange(n), np.ones(n, dtype=int), np.arange(n, 2 * n), pheno


class TestAssortativePairPartners:
    def _make_pop(self, rng, n=2000):
        """Create a test population with known pheno."""
        sex = rng.binomial(n=1, p=0.5, size=n)
        pheno = rng.standard_normal((n, 6))
        male_idxs = np.where(sex == 1)[0]
        female_idxs = np.where(sex == 0)[0]
        male_counts = np.ones(len(male_idxs), dtype=int)
        female_counts = np.ones(len(female_idxs), dtype=int)
        # Balance
        M = min(male_counts.sum(), female_counts.sum())
        male_counts = male_counts[:M]
        male_idxs = male_idxs[:M]
        female_counts = female_counts[:M]
        female_idxs = female_idxs[:M]
        return male_idxs, male_counts, female_idxs, female_counts, pheno

    def test_shape(self, rng):
        mi, mc, fi, fc, pheno = self._make_pop(rng)
        pairs, _ = _assortative_pair_partners(rng, mi, mc, fi, fc, pheno, 0.3, 0.0, rho_w=0.0)
        assert pairs.shape == (mc.sum(), 2)

    def test_positive_correlation(self, rng):
        mi, mc, fi, fc, pheno = self._make_pop(rng, 5000)
        pairs, _ = _assortative_pair_partners(rng, mi, mc, fi, fc, pheno, 0.5, 0.0, rho_w=0.0)
        liab1_m = pheno[pairs[:, 0], :3].sum(axis=1)
        liab1_f = pheno[pairs[:, 1], :3].sum(axis=1)
        corr = np.corrcoef(liab1_m, liab1_f)[0, 1]
        assert corr > 0.15

    def test_negative_correlation(self, rng):
        mi, mc, fi, fc, pheno = self._make_pop(rng, 5000)
        pairs, _ = _assortative_pair_partners(rng, mi, mc, fi, fc, pheno, -0.5, 0.0, rho_w=0.0)
        liab1_m = pheno[pairs[:, 0], :3].sum(axis=1)
        liab1_f = pheno[pairs[:, 1], :3].sum(axis=1)
        corr = np.corrcoef(liab1_m, liab1_f)[0, 1]
        assert corr < -0.15

    def test_negative_trait2_single_trait_branch(self, rng):
        mi, mc, fi, fc, pheno = self._make_pop(rng, 2000)
        pairs, _ = _assortative_pair_partners(rng, mi, mc, fi, fc, pheno, 0.0, -0.5, rho_w=0.0)
        assert pairs.shape == (mc.sum(), 2)

    def test_dedup_breaks_when_no_non_duplicates(self, rng, monkeypatch):
        """Defensive branch: if all assortative pairs are flagged duplicate, stop swapping."""
        monkeypatch.setattr(mating_mod, "_find_duplicate_pairs", lambda matings: np.ones(len(matings), dtype=bool))
        male_idxs = np.array([0, 1])
        female_idxs = np.array([2, 3])
        counts = np.ones(2, dtype=int)
        pheno = rng.standard_normal((4, 6))
        pairs, _ = _assortative_pair_partners(rng, male_idxs, counts, female_idxs, counts, pheno, 0.3, 0.0)
        assert pairs.shape == (2, 2)

    def test_both_traits_positive(self, rng):
        mi, mc, fi, fc, pheno = self._make_pop(rng, 10000)
        pairs, _ = _assortative_pair_partners(
            rng,
            mi,
            mc,
            fi,
            fc,
            pheno,
            0.4,
            0.3,
            rho_w=0.25,
        )
        liab1_m = pheno[pairs[:, 0], :3].sum(axis=1)
        liab1_f = pheno[pairs[:, 1], :3].sum(axis=1)
        liab2_m = pheno[pairs[:, 0], 3:].sum(axis=1)
        liab2_f = pheno[pairs[:, 1], 3:].sum(axis=1)
        corr1 = np.corrcoef(liab1_m, liab1_f)[0, 1]
        corr2 = np.corrcoef(liab2_m, liab2_f)[0, 1]
        assert abs(corr1 - 0.4) < 0.05
        assert abs(corr2 - 0.3) < 0.05

    def test_mixed_sign(self, rng):
        mi, mc, fi, fc, pheno = self._make_pop(rng, 10000)
        pairs, _ = _assortative_pair_partners(
            rng,
            mi,
            mc,
            fi,
            fc,
            pheno,
            0.4,
            -0.3,
            rho_w=0.25,
        )
        liab1_m = pheno[pairs[:, 0], :3].sum(axis=1)
        liab1_f = pheno[pairs[:, 1], :3].sum(axis=1)
        liab2_m = pheno[pairs[:, 0], 3:].sum(axis=1)
        liab2_f = pheno[pairs[:, 1], 3:].sum(axis=1)
        corr1 = np.corrcoef(liab1_m, liab1_f)[0, 1]
        corr2 = np.corrcoef(liab2_m, liab2_f)[0, 1]
        assert abs(corr1 - 0.4) < 0.05
        assert abs(corr2 - (-0.3)) < 0.05

    def test_cross_trait_symmetric(self, rng):
        """Cross-trait mate correlations should be approximately symmetric."""
        mi, mc, fi, fc, pheno = self._make_pop(rng, 20000)
        pairs, _ = _assortative_pair_partners(
            rng,
            mi,
            mc,
            fi,
            fc,
            pheno,
            0.4,
            0.3,
            rho_w=0.25,
        )
        liab1_m = pheno[pairs[:, 0], :3].sum(axis=1)
        liab1_f = pheno[pairs[:, 1], :3].sum(axis=1)
        liab2_m = pheno[pairs[:, 0], 3:].sum(axis=1)
        liab2_f = pheno[pairs[:, 1], 3:].sum(axis=1)
        corr12 = np.corrcoef(liab1_m, liab2_f)[0, 1]  # F1 x M2
        corr21 = np.corrcoef(liab2_m, liab1_f)[0, 1]  # F2 x M1
        assert abs(corr12 - corr21) < 0.05

    @pytest.mark.parametrize("m", [0, 1])
    def test_both_traits_tiny_slot_counts(self, rng, m):
        """M=0 used to divide by zero and M=1 to loop forever; neither has anything to sort."""
        pheno = rng.standard_normal((2 * m, 6))
        ones = np.ones(m, dtype=int)
        pairs, _ = _assortative_pair_partners(
            rng, np.arange(m), ones, np.arange(m, 2 * m), ones, pheno, 0.3, 0.3, rho_w=0.5
        )
        assert pairs.shape == (m, 2)
        assert sorted(pairs[:, 0]) == list(range(m, 2 * m))

    def test_both_traits_two_slots_raise(self, rng):
        """Two slots make every realised trait correlation +/-1 (ADR 0024)."""
        pheno = rng.standard_normal((4, 6))
        ones = np.ones(2, dtype=int)
        with pytest.raises(ValueError, match=r"female within-person trait correlation is -?1\.000000"):
            _assortative_pair_partners(rng, np.arange(2), ones, np.arange(2, 4), ones, pheno, 0.3, 0.3, rho_w=0.5)

    @pytest.mark.parametrize("sex", ["female", "male"])
    @pytest.mark.parametrize("trait", [1, 2])
    def test_both_traits_constant_trait_raises(self, rng, sex, trait):
        mi, mc, fi, fc, pheno = self._make_pop(rng, 1000)
        idxs = fi if sex == "female" else mi
        pheno[np.ix_(idxs, [3 * (trait - 1)])] = 0.7
        pheno[np.ix_(idxs, [3 * (trait - 1) + 1, 3 * (trait - 1) + 2])] = 0.0
        with pytest.raises(ValueError, match=f"{sex} trait-{trait} liability is constant.*single-trait"):
            _assortative_pair_partners(rng, mi, mc, fi, fc, pheno, 0.3, 0.3, rho_w=0.5)

    @pytest.mark.parametrize("sex", ["female", "male"])
    @pytest.mark.parametrize("relation", ["identical", "opposite", "nearly_collinear"])
    def test_both_traits_collinear_traits_raise(self, rng, sex, relation):
        mi, mc, fi, fc, pheno = self._make_pop(rng, 1000)
        idxs = fi if sex == "female" else mi
        trait1 = pheno[idxs, :3]
        trait2 = {
            "identical": trait1,
            "opposite": -trait1,
            "nearly_collinear": trait1 + 1e-5 * rng.standard_normal(trait1.shape),
        }[relation]
        pheno[np.ix_(idxs, [3, 4, 5])] = trait2
        with pytest.raises(ValueError, match=f"realised {sex} within-person trait correlation.*single-trait"):
            _assortative_pair_partners(rng, mi, mc, fi, fc, pheno, 0.3, 0.3, rho_w=0.5)

    @pytest.mark.parametrize(("rho", "raises"), [(1.0 - 5e-7, True), (1.0 - 2e-6, False)])
    def test_both_traits_collinearity_cutoff(self, rho, raises):
        """|r| > 1 - 1e-6 is collinear; just inside the cutoff the conditional draw still runs."""
        rng = np.random.default_rng(3)
        R = [[1.0, rho], [rho, 1.0]]
        mi, ones, fi, pheno = _exact_two_trait_pop(rng, 2000, R, R)
        call = partial(
            _assortative_pair_partners, rng, mi, ones, fi, ones, pheno, 0.3, 0.3, assort_matrix=0.3 * np.array(R)
        )
        if raises:
            with pytest.raises(ValueError, match="collinear"):
                call()
        else:
            assert call()[0].shape == (2000, 2)

    def test_both_traits_infeasible_realised_correlation_raises(self):
        """Configured rho_w 0.25 admits R_mf below; realised within-sex rho 0.33 does not."""
        rng = np.random.default_rng(734)
        R = [[1.0, 0.33], [0.33, 1.0]]
        mi, ones, fi, pheno = _exact_two_trait_pop(rng, 20_000, R, R)
        with pytest.raises(
            ValueError, match=r"R_mf=\[\[0.9, 0.225\], \[0.225, 0.9\]\].*female 0.3300, male 0.3300.*eigenvalue -0.0"
        ):
            _assortative_pair_partners(rng, mi, ones, fi, ones, pheno, 0.9, 0.9, rho_w=0.25)

    @pytest.mark.parametrize(("female_rho", "male_rho"), [(0.0, 0.0), (-0.5, 0.0), (0.0, -0.5)])
    def test_both_traits_feasibility_checks_each_sex_correlation(self, female_rho, male_rho):
        """Either sex's realised correlation alone can make R_mf infeasible."""
        rng = np.random.default_rng(5)
        R_mf = [[0.6, 0.3], [0.3, 0.2]]
        R_ff = [[1.0, female_rho], [female_rho, 1.0]]
        R_mm = [[1.0, male_rho], [male_rho, 1.0]]
        mi, ones, fi, pheno = _exact_two_trait_pop(rng, 2000, R_ff, R_mm)
        call = partial(_assortative_pair_partners, rng, mi, ones, fi, ones, pheno, 0.6, 0.2, assort_matrix=R_mf)
        if female_rho == male_rho == 0.0:
            assert call()[0].shape == (2000, 2)
        else:
            with pytest.raises(
                ValueError, match=rf"female -?{female_rho:.4f}, male -?{male_rho:.4f}\): .* eigenvalue -0\.0"
            ):
                call()

    @pytest.mark.parametrize(("eps", "raises"), [(0.0, False), (1e-10, False), (1e-7, True)])
    def test_both_traits_conditional_eigenvalue_tolerance(self, eps, raises):
        """A singular conditional covariance is feasible; negatives within 1e-8 are roundoff."""
        rng = np.random.default_rng(9)
        identity = [[1.0, 0.0], [0.0, 1.0]]
        mi, ones, fi, pheno = _exact_two_trait_pop(rng, 2000, identity, identity)
        d = np.sqrt(1.0 + eps)
        call = partial(
            _assortative_pair_partners, rng, mi, ones, fi, ones, pheno, d, 0.3, assort_matrix=[[d, 0.0], [0.0, 0.3]]
        )
        if raises:
            with pytest.raises(ValueError, match=r"eigenvalue -1e-07 < 0"):
                call()
        else:
            assert call()[0].shape == (2000, 2)

    def test_both_traits_correlated_population_hits_all_four_targets(self):
        """Seeded feasible case with correlated traits: every R_mf entry is realised."""
        rng = np.random.default_rng(11)
        R = [[1.0, 0.5], [0.5, 1.0]]
        R_mf = np.array([[0.4, 0.2], [0.2, 0.3]])
        mi, ones, fi, pheno = _exact_two_trait_pop(rng, 20_000, R, R)
        pairs, _ = _assortative_pair_partners(rng, mi, ones, fi, ones, pheno, 0.4, 0.3, assort_matrix=R_mf)
        f = stats.zscore(pheno[pairs[:, 0]][:, [0, 3]])
        m = stats.zscore(pheno[pairs[:, 1]][:, [0, 3]])
        np.testing.assert_allclose(f.T @ m / len(pairs), R_mf, atol=0.01)

    def test_both_traits_mate_liabilities_bivariate_normal_in_tail(self, rng):
        """Joint upper-tail frequency matches a bivariate normal with the realised r (issue #34).

        Moment matching hit the Pearson targets but put 1.58x the Gaussian mass
        in the joint K=0.1 tail of trait 1; the copula draw sits at 1.00 (SD ~0.02).
        """
        mi, mc, fi, fc, pheno = self._make_pop(rng, 200_000)
        pairs, _ = _assortative_pair_partners(rng, mi, mc, fi, fc, pheno, 0.4, 0.3, rho_w=0.0)
        t = stats.norm.ppf(0.9)
        for cols in (slice(0, 3), slice(3, 6)):
            f = stats.zscore(pheno[pairs[:, 0], cols].sum(axis=1))
            m = stats.zscore(pheno[pairs[:, 1], cols].sum(axis=1))
            r = np.corrcoef(f, m)[0, 1]
            gaussian = stats.multivariate_normal([0.0, 0.0], [[1.0, r], [r, 1.0]]).cdf([-t, -t])
            assert np.mean((f > t) & (m > t)) / gaussian == pytest.approx(1.0, abs=0.08)


# ---------------------------------------------------------------------------
# mating: assortative mating integration
# ---------------------------------------------------------------------------


class TestMatingAssortative:
    def test_assort_without_pheno_raises(self, rng):
        sex = rng.binomial(n=1, p=0.5, size=500)
        with pytest.raises(ValueError, match="pheno must be provided"):
            _mating_standard(rng, sex, 0.5, 0.02, pheno=None, assort1=0.3)


# ---------------------------------------------------------------------------
# resolve_per_gen_param
# ---------------------------------------------------------------------------


class TestResolvePerGenParam:
    def test_scalar_returns_constant_list(self):
        result = resolve_per_gen_param(0.3, 5, name="E1")
        assert result == [0.3, 0.3, 0.3, 0.3, 0.3]

    def test_dict_forward_fill(self):
        result = resolve_per_gen_param({0: 0.2, 2: 0.5}, 4, name="E1")
        assert result == [0.2, 0.2, 0.5, 0.5]

    def test_dict_all_keys(self):
        result = resolve_per_gen_param({0: 0.1, 1: 0.2, 2: 0.3}, 3, name="E1")
        assert result == [0.1, 0.2, 0.3]

    def test_negative_scalar_raises(self):
        with pytest.raises(ValueError, match="must be >= 0"):
            resolve_per_gen_param(-0.1, 3, name="E1")

    def test_negative_dict_value_raises(self):
        with pytest.raises(ValueError, match="must be >= 0"):
            resolve_per_gen_param({0: -0.1}, 3, name="E1")

    def test_no_key_le_zero_raises(self):
        with pytest.raises(ValueError, match="must have a key <= 0"):
            resolve_per_gen_param({2: 0.5}, 3, name="E1")

    def test_non_scalar_non_dict_raises(self):
        with pytest.raises(TypeError, match="must be a scalar or dict"):
            resolve_per_gen_param([0.1], 3, name="E1")

    def test_empty_dict_raises(self):
        with pytest.raises(ValueError, match="must not be empty"):
            resolve_per_gen_param({}, 3, name="E1")


# ---------------------------------------------------------------------------
# Per-generation variance
# ---------------------------------------------------------------------------


class TestPerGenerationVariance:
    def test_per_gen_E_total_variance(self):
        """Total liability variance should match A + C + E per generation."""
        params = dict(
            seed=99,
            N=10000,
            G_ped=3,
            G_sim=3,
            mating_lambda=0.5,
            p_mztwin=0.02,
            A1=0.5,
            C1=0.0,
            A2=0.5,
            C2=0.0,
            E1={0: 0.2, 1: 0.5, 2: 1.0},
            E2=0.3,
            rA=0.0,
            rC=0.0,
        )
        ped = run_simulation(**params).pedigree

        for gen_idx, expected_E1 in [(0, 0.2), (1, 0.5), (2, 1.0)]:
            gen = ped.filter(pl.col("generation") == gen_idx)
            liab_var = gen["liability1"].var()
            expected_total = 0.5 + 0.0 + expected_E1
            assert abs(liab_var - expected_total) < 0.15, (
                f"Gen {gen_idx}: Var(L1) = {liab_var:.3f}, expected ~{expected_total:.1f}"
            )


# ---------------------------------------------------------------------------
# Cross-trait unique environment correlation (rE)
# ---------------------------------------------------------------------------


class TestCrossTraitRE:
    def test_rE_positive_correlates_E(self):
        """With rE=0.5, E1 and E2 should be positively correlated within individuals."""
        params = dict(
            seed=42,
            N=5000,
            G_ped=2,
            G_sim=2,
            mating_lambda=0.5,
            p_mztwin=0.02,
            A1=0.5,
            C1=0.2,
            E1=0.3,
            A2=0.5,
            C2=0.2,
            E2=0.3,
            rA=0.0,
            rC=0.0,
            rE=0.5,
        )
        ped = run_simulation(**params).pedigree
        founders = ped.filter(pl.col("generation") == 0)
        corr = np.corrcoef(founders["E1"].to_numpy(), founders["E2"].to_numpy())[0, 1]
        assert abs(corr - 0.5) < 0.1, f"Expected rE ≈ 0.5, got {corr:.3f}"

    def test_rE_does_not_share_E_between_siblings(self):
        """rE correlates E across traits, not across individuals."""
        params = dict(
            seed=42,
            N=2000,
            G_ped=2,
            G_sim=2,
            mating_lambda=0.5,
            p_mztwin=0.02,
            A1=0.5,
            C1=0.2,
            E1=0.3,
            A2=0.5,
            C2=0.2,
            E2=0.3,
            rA=0.0,
            rC=0.0,
            rE=0.8,
        )
        ped = run_simulation(**params).pedigree
        non_founders = ped.filter(pl.col("mother") != -1)
        # Siblings should NOT share E values (E is unique per person)
        per_mother = non_founders.group_by("mother").agg(
            pl.col("E1").n_unique().alias("n_unique_E1"),
            pl.len().alias("n_sibs"),
        )
        multi_sib = per_mother.filter(pl.col("n_sibs") > 1)
        if len(multi_sib) > 0:
            assert (multi_sib["n_unique_E1"] > 1).all(), "Siblings should have different E1 values"


# ---------------------------------------------------------------------------
# Wright-Fisher mating model
# ---------------------------------------------------------------------------


class TestMatingWF:
    """Unit tests for the ``_mating_wf`` sex-structured WF sampler."""

    def test_shapes(self):
        rng = np.random.default_rng(42)
        sex = rng.binomial(size=200, n=1, p=0.5)
        parents, twins, hh = _mating_wf(rng, sex, N=200, generation=0)
        assert parents.shape == (200, 2)
        assert twins.shape == (0, 2)
        assert hh.shape == (200,)

    def test_no_females_raises(self):
        rng = np.random.default_rng(3)
        sex = np.ones(50, dtype=int)  # all male
        with pytest.raises(ValueError, match=r"generation 5.*female"):
            _mating_wf(rng, sex, N=50, generation=5)

    def test_no_males_raises(self):
        rng = np.random.default_rng(4)
        sex = np.zeros(50, dtype=int)  # all female
        with pytest.raises(ValueError, match=r"generation 9.*male"):
            _mating_wf(rng, sex, N=50, generation=9)


class TestRunSimulationWF:
    """End-to-end sanity for ``run_simulation(mating_model='wright_fisher')``."""

    @staticmethod
    def _wf_params(**overrides):
        # Inherited defaults of mating_lambda / p_mztwin must flow through
        # silently — WF's gating in run_simulation skips the standard-only
        # validation that would otherwise reject p_mztwin=0.02 etc.
        base = dict(
            seed=42,
            N=500,
            G_ped=3,
            mating_lambda=0.5,
            p_mztwin=0.02,
            A1=0.5,
            C1=0.0,
            E1=0.5,
            A2=0.4,
            C2=0.0,
            E2=0.6,
            rA=0.0,
            rC=0.0,
            rE=0.0,
            mating_model="wright_fisher",
        )
        base.update(overrides)
        return base

    def test_C_still_works_under_wf(self):
        ped = run_simulation(**self._wf_params(C1=0.2, E1=0.3)).pedigree
        # Household-grouped C: variance across households should be ≈ 0.2; total variance > 0.
        assert ped["C1"].var() > 0.05
        # Within a household, C is a single value.
        non_founders = ped.filter(pl.col("mother") != -1)
        c1_per_hh = non_founders.group_by("household_id").agg(pl.col("C1").n_unique())
        assert (c1_per_hh["C1"] == 1).all()

    def test_invalid_mating_model_raises(self):
        with pytest.raises(ValueError, match="mating_model must be"):
            run_simulation(**{**self._wf_params(), "mating_model": "foo"})

    def test_standard_model_unchanged_when_omitted(self):
        """Omitting ``mating_model`` runs the standard model, not Wright-Fisher."""
        params = {**self._wf_params(N=200)}
        del params["mating_model"]
        omitted = run_simulation(**params).pedigree
        assert_frame_equal(omitted, run_simulation(**params, mating_model="standard").pedigree)
        assert not omitted.equals(run_simulation(**params, mating_model="wright_fisher").pedigree)

    def test_output_independent_of_mating_lambda(self):
        """Under WF, mating_lambda is a no-op — changing it must not change output."""
        ped_a = run_simulation(**self._wf_params(mating_lambda=0.5)).pedigree
        ped_b = run_simulation(**self._wf_params(mating_lambda=10.0)).pedigree
        assert_frame_equal(ped_a, ped_b)


class TestAssortMatrixValidation:
    """Validation branches for the explicit ``assort_matrix`` argument."""

    def test_wrong_shape_raises(self, default_params):
        with pytest.raises(ValueError, match="must be 2x2"):
            run_simulation(**{**default_params, "assort_matrix": [[0.1]]})

    def test_not_symmetric_raises(self, default_params):
        with pytest.raises(ValueError, match="must be symmetric"):
            run_simulation(**{**default_params, "assort_matrix": [[0.2, 0.05], [0.07, 0.2]]})

    def test_diagonal_out_of_range_raises(self, default_params):
        with pytest.raises(ValueError, match=r"assort_matrix\[0,0\]"):
            run_simulation(**{**default_params, "assort_matrix": [[1.5, 0.0], [0.0, 0.2]]})

    def test_happy_path(self, default_params):
        """Valid assort_matrix runs end-to-end."""
        ped = run_simulation(**{**default_params, "assort_matrix": [[0.2, 0.05], [0.05, 0.15]]}).pedigree
        assert len(ped) == default_params["N"] * default_params["G_ped"]
        assert "twin" in ped.columns


class TestPSDFailure:
    """The 4x4 mate-correlation matrix must be PSD across all generations."""

    def test_non_psd_off_diagonal_raises(self, default_params):
        # Force rho_w=0 by zeroing the cross-trait correlations, then push the
        # assort_matrix off-diagonal large enough that Sigma_4 = [[I, R_mf],
        # [R_mf, I]] has min-eigenvalue 1 - λ_max(R_mf) < 0.
        with pytest.raises(ValueError, match="not PSD"):
            run_simulation(
                **{
                    **default_params,
                    "rA": 0.0,
                    "rC": 0.0,
                    "rE": 0.0,
                    "assort_matrix": [[0.8, 0.95], [0.95, 0.8]],
                }
            )


class TestSimulateCLI:
    """End-to-end CLI for ``simace.simulation.simulate:cli``."""

    BASE_ARGS = ("--seed", "7", "--N", "100", "--G-ped", "2", "--G-sim", "2")
    BASE_KWARGS = {
        "seed": 7,
        "N": 100,
        "G_ped": 2,
        "G_sim": 2,
        "mating_lambda": 0.5,
        "p_mztwin": 0.004,
        "A1": 0.5,
        "C1": 0.2,
        "A2": 0.5,
        "C2": 0.2,
        "rA": 0.5,
        "rC": 0.3,
    }

    def test_writes_pedigree_only(self, tmp_path):
        from simace.simulation.simulate import cli as simulate_cli

        out_pedigree = tmp_path / "pedigree.parquet"
        simulate_cli([*self.BASE_ARGS, "--E1", "0.3", "--E2", "0.3", "--output-pedigree", str(out_pedigree)])

        ped = pl.read_parquet(out_pedigree)
        assert len(ped) == 100 * 2
        assert {"id", "mother", "father", "twin", "A1", "C1", "E1"}.issubset(ped.columns)
        assert sorted(p.name for p in tmp_path.iterdir()) == ["pedigree.parquet"]

    def test_json_flags_match_the_in_process_call(self, tmp_path):
        """--assort-matrix and a per-generation --E1 map reach run_simulation as the config values would."""
        from simace.core.parquet import save_parquet
        from simace.simulation.simulate import cli as simulate_cli

        out_pedigree = tmp_path / "pedigree.parquet"
        simulate_cli(
            [
                *self.BASE_ARGS,
                "--E1",
                '{"0": 0.3, "1": 0.4}',
                "--E2",
                "0.3",
                "--assort-matrix",
                "[[0.2, 0.05], [0.05, 0.15]]",
                "--output-pedigree",
                str(out_pedigree),
            ]
        )

        expected = run_simulation(
            **self.BASE_KWARGS,
            E1={0: 0.3, 1: 0.4},
            E2=0.3,
            assort_matrix=[[0.2, 0.05], [0.05, 0.15]],
        ).pedigree
        expected_path = tmp_path / "expected.parquet"
        save_parquet(expected, expected_path)
        assert_frame_equal(pl.read_parquet(out_pedigree), pl.read_parquet(expected_path))
