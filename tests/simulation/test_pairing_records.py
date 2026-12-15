"""Single-trait Metropolis refinement and the per-iteration pairing records (ADR 0032; issues #73, #74)."""

import numpy as np
import pytest

import simace.simulation.mating as mating_mod
import simace.simulation.records as records_mod
from simace.simulation.assortment import METROPOLIS_TOL, read_mating_log
from simace.simulation.mating import _assortative_pair_partners, balance_mating_slots, draw_mating_counts
from simace.simulation.pairing_kernels import (
    _draw_pairs,
    _find_duplicate_pairs,
    _metropolis_full,
    _metropolis_full_python,
    _metropolis_single,
)
from simace.simulation.records import AssortativePairing
from simace.simulation.simulate import run_simulation

_SIM = dict(
    N=1000,
    G_ped=3,
    G_sim=5,
    mating_lambda=0.5,
    p_mztwin=0.02,
    A1=0.5,
    C1=0.2,
    A2=0.4,
    C2=0.2,
    rA=0.3,
    rC=0.0,
    E1=0.3,
    E2=0.4,
)


def _population(rng, n, lam):
    sex = rng.integers(0, 2, n)
    pheno = np.zeros((n, 6))
    pheno[:, 0] = rng.standard_normal(n)
    pheno[:, 3] = rng.standard_normal(n)
    mi, fi = np.where(sex == 1)[0], np.where(sex == 0)[0]
    mc, fc = balance_mating_slots(rng, draw_mating_counts(rng, len(mi), lam), draw_mating_counts(rng, len(fi), lam))
    return mi, mc, fi, fc, pheno


def _slot_r(pheno, matings, col):
    x, y = pheno[matings[:, 0], col], pheno[matings[:, 1], col]
    return float(np.mean((x - x.mean()) / x.std() * (y - y.mean()) / y.std()))


@pytest.mark.parametrize("assort", [-0.8, -0.2, 0.2, 0.8])
@pytest.mark.parametrize(("n", "lam"), [(150, 3.0), (2000, 0.5), (2000, 3.0)])
@pytest.mark.parametrize("trait", [1, 2])
def test_single_trait_swaps_pin_the_slot_correlation(assort, n, lam, trait):
    rng = np.random.default_rng(abs(hash((assort, n, lam, trait))) % 2**32)
    mi, mc, fi, fc, pheno = _population(rng, n, lam)
    a1, a2 = (assort, 0.0) if trait == 1 else (0.0, assort)
    matings, record = _assortative_pair_partners(rng, mi, mc, fi, fc, pheno, a1, a2)
    assert record.mode == "single"
    assert record.converged
    assert set(record.errors) == {f"r{trait}"}
    realized = _slot_r(pheno, matings, 0 if trait == 1 else 3)
    assert abs(realized - assort) < METROPOLIS_TOL
    assert record.errors[f"r{trait}"] == pytest.approx(realized - assort, abs=1e-12)
    assert record.duplicates_left == int(_find_duplicate_pairs(matings).sum())


def test_the_single_trait_kernel_never_creates_a_duplicate_couple():
    rng = np.random.default_rng(0)
    # 300 mothers with 3 slots each, 900 distinct fathers: no duplicate to start with.
    mothers = np.repeat(np.arange(300), 3)
    fathers = np.arange(1000, 1900, dtype=np.int64)
    rng.shuffle(fathers)
    fz = rng.standard_normal(300)[mothers]
    fz = (fz - fz.mean()) / fz.std()
    mz = rng.standard_normal(900)
    mz = (mz - mz.mean()) / mz.std()
    rows = np.argsort(mothers, kind="stable")
    rows_ptr = np.arange(0, 901, 3, dtype=np.int64)
    S, proposals = _metropolis_single(
        fz, mz, fathers, mothers, rows_ptr, rows, float(fz @ mz), 0.9 * 900, 900, 1e-9, 8 * 900, 7
    )
    assert proposals == 8 * 900  # the tolerance is unreachable, so it runs to the cap
    assert not _find_duplicate_pairs(np.column_stack([mothers, fathers])).any()
    assert float(fz @ mz) == pytest.approx(S, abs=1e-6)  # S tracks the swapped fathers' values


def test_an_unreachable_tolerance_is_recorded_as_not_converged(monkeypatch):
    rng = np.random.default_rng(1)
    mi, mc, fi, fc, pheno = _population(rng, 1000, 0.5)
    monkeypatch.setattr(mating_mod, "METROPOLIS_TOL", 0.0)
    monkeypatch.setattr(records_mod, "METROPOLIS_TOL", 0.0)
    _, record = _assortative_pair_partners(rng, mi, mc, fi, fc, pheno, 0.4, 0.0)
    assert not record.converged
    assert record.proposals == record.max_proposals == 8 * record.M


@pytest.mark.parametrize(
    ("overrides", "modes"),
    [
        ({}, {"random"}),
        ({"assort1": 0.3}, {"single"}),
        ({"assort1": 0.3, "assort2": 0.3}, {"both"}),
        ({"assort1": {0: 0.0, 3: 0.3}}, {"random", "single"}),
        ({"mating_model": "wright_fisher"}, {"wright_fisher"}),
    ],
)
def test_run_simulation_records_one_pairing_per_iteration(overrides, modes):
    log = run_simulation(seed=3, **{**_SIM, **overrides}).pairing
    assert [r.iteration for r in log] == list(range(_SIM["G_sim"]))
    burnin = _SIM["G_sim"] - _SIM["G_ped"]
    assert [r.generation for r in log] == [i - burnin for i in range(_SIM["G_sim"])]
    assert {r.to_dict()["mode"] for r in log} == modes
    for r in log:
        if isinstance(r.pairing, AssortativePairing):
            assert r.pairing.converged


def test_the_cli_writes_the_pairing_records(tmp_path):
    from simace.simulation.simulate import cli as simulate_cli

    args = [
        "--seed",
        "3",
        "--N",
        "300",
        "--G-ped",
        "2",
        "--G-sim",
        "3",
        "--E1",
        "0.3",
        "--E2",
        "0.4",
        "--assort1",
        "0.3",
        "--output-pedigree",
        str(tmp_path / "pedigree.parquet"),
        "--output-mating",
        str(tmp_path / "mating.yaml"),
    ]
    simulate_cli(args)
    log = read_mating_log(tmp_path / "mating.yaml")
    assert [(r["iteration"], r["generation"], r["mode"]) for r in log] == [
        (0, -1, "single"),
        (1, 0, "single"),
        (2, 1, "single"),
    ]
    assert all(r["converged"] and set(r["errors"]) == {"r1"} for r in log)


def test_with_an_odd_number_of_rows_the_last_row_is_proposed():
    """Only swaps with row M - 1 can improve here; the kernel must propose it (review finding on #74)."""
    M = 7
    fz = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    mz = np.array([-1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 1.0])  # any swap with row 6 moves S from 1 to -1
    mothers = np.arange(M, dtype=np.int64)
    fathers = np.arange(100, 100 + M, dtype=np.int64)
    rows, rows_ptr = np.arange(M, dtype=np.int64), np.arange(M + 1, dtype=np.int64)
    s_final, _ = _metropolis_single(fz, mz, fathers, mothers, rows_ptr, rows, float(fz @ mz), -1.0, M, 1e-9, 8 * M, 3)
    assert s_final == pytest.approx(-1.0)
    assert fathers[6] != 106


def test_a_constant_active_trait_is_left_unrefined_and_not_converged():
    rng = np.random.default_rng(4)
    mi, mc, fi, fc, pheno = _population(rng, 400, 0.5)
    pheno[:, 0] = 0.0  # trait 1 is constant
    _, record = _assortative_pair_partners(rng, mi, mc, fi, fc, pheno, 0.3, 0.0)
    assert record.errors == {}
    assert record.proposals == 0
    assert not record.converged


def test_the_shared_proposal_draw_reaches_the_last_row_when_m_is_odd():
    """Both kernels draw their pairs with ``_draw_pairs``; with M odd, row M - 1 must enter the proposed prefix."""
    M = 7
    indices = np.arange(M, dtype=np.int64)
    np.random.seed(0)  # noqa: NPY002  # _draw_pairs called from Python uses NumPy's legacy RNG
    seen = set()
    for _ in range(50):
        _draw_pairs(indices, M - 1)
        seen.update(int(i) for i in indices[: M - 1])
    assert seen == set(range(M))
    assert sorted(indices) == list(range(M))  # still a permutation


def test_the_both_trait_kernel_proposes_the_last_row_when_m_is_odd():
    """Driving _metropolis_full itself: only swaps with row M - 1 move S1 to its target."""
    M = 7
    fz = np.zeros((M, 2))
    mz = np.zeros((M, 2))
    fz[6, 0], mz[:, 0] = 1.0, [-1.0] * 6 + [1.0]
    mothers = np.arange(M, dtype=np.int64)
    fathers = np.arange(100, 100 + M, dtype=np.int64)
    rows, rows_ptr = np.arange(M, dtype=np.int64), np.arange(M + 1, dtype=np.int64)
    s1 = float(fz[:, 0] @ mz[:, 0])
    s1, *_ = _metropolis_full(
        fz, mz, fathers, mothers, rows_ptr, rows, s1, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, M, 1e-9, 8 * M, 3
    )
    assert s1 == pytest.approx(-1.0)
    assert fathers[6] != 106


def test_the_python_reference_kernel_is_deterministic_under_its_seed():
    rng = np.random.default_rng(2)
    M = 301
    fz = rng.standard_normal((M, 2))
    mz = rng.standard_normal((M, 2))
    mothers = np.arange(M, dtype=np.int64)
    rows, rows_ptr = np.arange(M, dtype=np.int64), np.arange(M + 1, dtype=np.int64)
    runs = []
    for _ in range(2):
        fathers = np.arange(M, dtype=np.int64)
        out = _metropolis_full_python(
            fz.copy(), mz.copy(), fathers, mothers, rows_ptr, rows, 0.0, 0.0, 0.0, 0.0, 30.0, 30.0, 0.0, 0.0,
            M, 1e-9, 4 * M, 9,
        )  # fmt: skip
        runs.append((fathers.copy(), out))
    assert np.array_equal(runs[0][0], runs[1][0])
    assert runs[0][1] == runs[1][1]


@pytest.mark.parametrize("lam", [0.5, 3.0])
@pytest.mark.parametrize("seed", range(4))
def test_both_trait_recorded_errors_match_the_final_pairing(lam, seed):
    """Whether or not dedup swapped, the recorded errors are the slot-level correlations of the returned couples."""
    rng = np.random.default_rng(100 + seed)
    mi, mc, fi, fc, pheno = _population(rng, 400, lam)
    matings, record = _assortative_pair_partners(rng, mi, mc, fi, fc, pheno, 0.3, 0.3, rho_w=0.0)
    errors = record.errors
    for name, (i, j) in {"r1": (0, 0), "r2": (3, 3), "r12": (0, 3), "r21": (3, 0)}.items():
        x, y = pheno[matings[:, 0], i], pheno[matings[:, 1], j]
        realized = float(np.mean((x - x.mean()) / x.std() * (y - y.mean()) / y.std()))
        assert errors[name] + (0.3 if name in ("r1", "r2") else 0.0) == pytest.approx(realized, abs=1e-9)


@pytest.mark.parametrize(("n", "lam"), [(200, 0.8), (1000, 0.8), (1000, 2.5)])
@pytest.mark.parametrize("seed", range(8))
def test_both_trait_pairing_leaves_no_duplicate_couple(n, lam, seed):
    """Dedup removes every duplicate couple and the swaps after it create none (issue #105)."""
    rng = np.random.default_rng([105, n, seed])
    mi, mc, fi, fc, pheno = _population(rng, n, lam)
    matings, record = _assortative_pair_partners(rng, mi, mc, fi, fc, pheno, 0.4, 0.3, rho_w=0.0)
    assert record.mode == "both"
    assert not _find_duplicate_pairs(matings).any()
    assert record.duplicates_left == 0


def test_the_both_trait_kernel_never_creates_a_duplicate_couple():
    rng = np.random.default_rng(0)
    # 300 mothers with 3 slots each over 40 fathers: swaps that would repeat a couple are common.
    M = 900
    mothers = np.repeat(np.arange(300), 3)
    fathers = np.concatenate([rng.choice(40, size=3, replace=False) for _ in range(300)]) + 1000
    fz = rng.standard_normal((300, 2))[mothers]
    mz = rng.standard_normal((40, 2))[fathers - 1000]
    rows, rows_ptr = np.arange(M, dtype=np.int64), np.arange(0, M + 1, 3, dtype=np.int64)
    sums = [float(fz[:, i] @ mz[:, j]) for i, j in ((0, 0), (1, 1), (0, 1), (1, 0))]
    *final, proposals = _metropolis_full(
        fz, mz, fathers, mothers, rows_ptr, rows, *sums, 0.9 * M, 0.9 * M, 0.0, 0.0, M, 1e-9, 8 * M, 7
    )
    assert proposals == 8 * M  # the tolerance is unreachable, so it runs to the cap
    assert not _find_duplicate_pairs(np.column_stack([mothers, fathers])).any()
    assert final[0] != sums[0]  # it did swap
    assert float(fz[:, 0] @ mz[:, 0]) == pytest.approx(final[0], abs=1e-6)  # the sums track the swapped fathers
