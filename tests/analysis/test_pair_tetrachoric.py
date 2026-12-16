"""Analyze's pairwise tetrachoric sections against a pair-list oracle (issue #60).

``r`` is fitted on tables from the relationship moments and ``se`` comes from
pg-phenotype's Relative-Pair Correlation. These tests check that the two
describe the same pairs: which pairs each entry holds, in which orientation,
and that the sample's rows are read at the right pedigree rows. ``r`` is
compared with a fit of a pair-list oracle's own 2×2 table and with
pg-phenotype's estimate. The SE is checked where its value is known: equal
to the every-pair SE when no two pairs share a person or an ancestor, and
above it when they do.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from pedigree_graph import PedigreeGraph
from pg_phenotype import Pedigree, Trait
from pg_phenotype.correlation import tetrachoric
from pg_phenotype.relative_pairs import correlation

from simace.analysis.stats import pair_tetrachoric
from simace.analysis.stats.correlations import MIN_PAIRS, compute_cross_trait_tetrachoric, compute_tetrachoric
from simace.analysis.stats.moments import relationship_moments_for
from simace.analysis.stats.pair_tetrachoric import compute_pair_tetrachoric
from simace.core.relationships import RELATIONSHIP_TYPES
from simace.simulation.simulate import run_simulation

_DIRECTED = ("MO", "FO")
_SIM = dict(
    seed=60, N=1500, G_ped=4, G_sim=4, mating_lambda=1.0, p_mztwin=0.05,
    A1=0.6, C1=0.1, E1=0.3, A2=0.5, C2=0.2, E2=0.3, rA=0.4, rC=0.3, assort1=0.0, assort2=0.0,
)  # fmt: skip


@pytest.fixture(scope="module")
def pedigree() -> pl.DataFrame:
    """A simulated pedigree with both traits thresholded at a prevalence near 0.25."""
    ped = run_simulation(**_SIM).pedigree
    return ped.with_columns(
        affected1=pl.col("liability1") > pl.col("liability1").quantile(0.75),
        affected2=pl.col("liability2") > pl.col("liability2").quantile(0.75),
    )


def _moments(df: pl.DataFrame, ped: pl.DataFrame):
    return relationship_moments_for(df, PedigreeGraph.from_frame(ped).view(ids=df["id"].to_numpy()))


def _sections(df: pl.DataFrame, ped: pl.DataFrame) -> dict:
    return compute_pair_tetrachoric(df, ped, moments=_moments(df, ped))


def _on_pedigree(df: pl.DataFrame, ped: pl.DataFrame, column: str) -> np.ndarray:
    """*column* of the sample at its pedigree rows, NaN elsewhere."""
    values = dict(zip(df["id"].to_list(), df[column].to_list(), strict=True))
    return np.array([values.get(ident, np.nan) for ident in ped["id"].to_list()], dtype=np.float64)


def _oracle(df: pl.DataFrame, ped: pl.DataFrame, code: str, first: str, second: str, keep=None) -> dict:
    """``{r, n_pairs}`` of *code* from the pair list: a symmetric category's pairs entered in both orders."""
    pairs = PedigreeGraph.from_frame(ped).relationship_pairs(categories=[code])[code]
    a, b = _on_pedigree(df, ped, first), _on_pedigree(df, ped, second)
    i, j = pairs.first_rows, pairs.second_rows
    in_sample = ~np.isnan(a[i]) & ~np.isnan(a[j])
    if keep is not None:
        in_sample &= keep(i, j)
    i, j = i[in_sample], j[in_sample]
    table = np.zeros((2, 2), dtype=np.int64)
    np.add.at(table, (a[i].astype(int), b[j].astype(int)), 1)
    if code not in _DIRECTED:
        np.add.at(table, (a[j].astype(int), b[i].astype(int)), 1)
    r = tetrachoric(table=table.tolist()).value if len(i) >= MIN_PAIRS else None
    return {"r": r, "n_pairs": len(i)}


def _assert_entry(got: dict, want: dict, where: object) -> None:
    assert got["n_pairs"] == want["n_pairs"], where
    if want["r"] is None:
        assert got["r"] is None, where
        assert got["se"] is None, where
    else:
        assert got["r"] == pytest.approx(want["r"], abs=1e-6), where


@pytest.mark.parametrize("code", RELATIONSHIP_TYPES)
def test_pooled_and_cross_trait_entries_match_the_pair_list(pedigree, code):
    got = _sections(pedigree, pedigree)
    for t in (1, 2):
        want = _oracle(pedigree, pedigree, code, f"affected{t}", f"affected{t}")
        assert want["n_pairs"] >= MIN_PAIRS, "fixture sanity: every category has pairs"
        _assert_entry(got["tetrachoric"][f"trait{t}"][code], want, (code, t))
        assert set(got["tetrachoric"][f"trait{t}"][code]) == {"r", "se", "n_pairs"}
    # Cross-trait: trait 1 of the first member (the offspring) against trait 2 of the second.
    want = _oracle(pedigree, pedigree, code, "affected1", "affected2")
    _assert_entry(got["cross_trait_tetrachoric"]["cross_person"][code], want, code)


def test_r_is_the_relative_pair_correlations_estimate(pedigree):
    """The tables give pg-phenotype's own estimate, so its SE belongs to the reported r."""
    got = _sections(pedigree, pedigree)
    frame = {c: pedigree[c].to_numpy() for c in ("id", "mother", "father", "twin", "sex")}
    traits = [Trait(pedigree[f"affected{t}"].to_numpy(), "binary") for t in (1, 2)]
    generation = pedigree["generation"].to_numpy()
    found = correlation(Pedigree(frame), traits, categories=list(RELATIONSHIP_TYPES), stratum=generation, se=True)
    last = int(generation.max())
    for code in RELATIONSHIP_TYPES:
        for t in (1, 2):
            cell = found.cell(code, first_trait=t - 1, second_trait=t - 1)
            entry = got["tetrachoric"][f"trait{t}"][code]
            assert entry["r"] == pytest.approx(cell.primary.value, abs=1e-6), (code, t)
            assert entry["se"] == cell.primary.se, (code, t)
            in_last = got["tetrachoric_by_generation"][f"gen{last}"][f"trait{t}"][code]
            assert in_last["r"] == pytest.approx(cell.strata[last].primary.value, abs=1e-6), (code, t)
            assert in_last["se"] == cell.strata[last].primary.se, (code, t)
        cross = found.cell(code, first_trait=0, second_trait=1)
        entry = got["cross_trait_tetrachoric"]["cross_person"][code]
        assert entry["r"] == pytest.approx(cross.primary.value, abs=1e-6), code
        assert entry["se"] == cross.primary.se, code


def test_an_se_pass_over_the_memory_budget_leaves_r_and_withholds_se(pedigree, monkeypatch, caplog):
    want = _sections(pedigree, pedigree)
    monkeypatch.setattr(pair_tetrachoric, "SE_MEMORY_BUDGET_BYTES", 1)
    with caplog.at_level("WARNING", logger=pair_tetrachoric.__name__):
        got = _sections(pedigree, pedigree)
    assert caplog.text.count("No clustered tetrachoric SE") == 1
    for code in RELATIONSHIP_TYPES:
        for section, key in (("tetrachoric", "trait1"), ("cross_trait_tetrachoric", "cross_person")):
            assert got[section][key][code] == {**want[section][key][code], "se": None}
        assert got["tetrachoric_by_sex"]["female"]["trait1"][code]["se"] is None
    assert got["cross_trait_tetrachoric"]["same_person"] == want["cross_trait_tetrachoric"]["same_person"]
    assert (want["cross_trait_tetrachoric"]["pairwise_se"], got["cross_trait_tetrachoric"]["pairwise_se"]) == (
        "clustered",
        "none",
    )


def test_pairwise_se_none_skips_the_passes_and_keeps_r(pedigree, monkeypatch):
    want = _sections(pedigree, pedigree)

    def no_pass(*args, **kwargs):
        raise AssertionError("pairwise_se='none' ran an SE pass")

    monkeypatch.setattr(pair_tetrachoric, "correlation", no_pass)
    moments = _moments(pedigree, pedigree)
    got = compute_pair_tetrachoric(pedigree, pedigree, moments=moments, pairwise_se="none")
    assert got["cross_trait_tetrachoric"]["pairwise_se"] == "none"
    for code in RELATIONSHIP_TYPES:
        for section, key in (("tetrachoric", "trait1"), ("cross_trait_tetrachoric", "cross_person")):
            assert got[section][key][code] == {**want[section][key][code], "se": None}
        for label in ("female", "male"):
            entry = got["tetrachoric_by_sex"][label]["trait2"][code]
            assert entry == {**want["tetrachoric_by_sex"][label]["trait2"][code], "se": None}


def test_an_unknown_pairwise_se_is_refused(pedigree):
    with pytest.raises(ValueError, match="pairwise_se must be one of"):
        compute_pair_tetrachoric(pedigree, pedigree, moments=_moments(pedigree, pedigree), pairwise_se="pairs")


def test_a_refused_second_pass_withholds_every_se(pedigree, monkeypatch):
    """The sex pass alone is refused: no section keeps an SE, so pairwise_se "none" is true of all four."""
    real = pair_tetrachoric.correlation
    calls = []

    def second_refused(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            kwargs["memory_budget_bytes"] = 1
        return real(*args, **kwargs)

    monkeypatch.setattr(pair_tetrachoric, "correlation", second_refused)
    got = _sections(pedigree, pedigree)
    assert len(calls) == 2
    assert got["cross_trait_tetrachoric"]["pairwise_se"] == "none"
    assert got["tetrachoric"]["trait1"]["FS"]["se"] is None
    assert got["tetrachoric_by_sex"]["male"]["trait1"]["FS"]["se"] is None
    assert got["tetrachoric"]["trait1"]["FS"]["r"] is not None


def test_every_pooled_entry_has_a_positive_se(pedigree):
    got = _sections(pedigree, pedigree)
    entries = [got["tetrachoric"][f"trait{t}"][code] for t in (1, 2) for code in RELATIONSHIP_TYPES]
    entries += list(got["cross_trait_tetrachoric"]["cross_person"].values())
    assert all(e["se"] is not None and e["se"] > 0 for e in entries)


def test_generation_entries_hold_the_offspring_or_both_members(pedigree):
    got = _sections(pedigree, pedigree)["tetrachoric_by_generation"]
    gen = pedigree["generation"].to_numpy()
    assert list(got) == [f"gen{g}" for g in sorted(set(gen.tolist()))[-3:]]
    for label, by_trait in got.items():
        g = int(label.removeprefix("gen"))
        for code in RELATIONSHIP_TYPES:
            # The first member of a parent-offspring pair is the offspring.
            keep = (
                (lambda i, j, g=g: gen[i] == g)
                if code in _DIRECTED
                else (lambda i, j, g=g: (gen[i] == g) & (gen[j] == g))
            )
            want = _oracle(pedigree, pedigree, code, "affected2", "affected2", keep)
            _assert_entry(by_trait["trait2"][code], want, (label, code))
            assert set(by_trait["trait2"][code]) == {"r", "se", "n_pairs", "liability_r"}


def test_sex_entries_hold_pairs_of_one_sex(pedigree):
    got = _sections(pedigree, pedigree)["tetrachoric_by_sex"]
    sex = pedigree["sex"].to_numpy()
    for value, label in ((0, "female"), (1, "male")):
        for code in RELATIONSHIP_TYPES:
            want = _oracle(
                pedigree, pedigree, code, "affected1", "affected1", lambda i, j, v=value: (sex[i] == v) & (sex[j] == v)
            )
            _assert_entry(got[label]["trait1"][code], want, (label, code))
    # A mother is female and a father male, so each has pairs under one sex only.
    assert got["male"]["trait1"]["MO"] == {"r": None, "se": None, "n_pairs": 0, "liability_r": None}
    assert got["female"]["trait1"]["FO"] == {"r": None, "se": None, "n_pairs": 0, "liability_r": None}
    assert got["female"]["trait1"]["MO"]["n_pairs"] > 0
    assert got["male"]["trait1"]["FO"]["n_pairs"] > 0


def test_liability_r_is_the_stratum_pearson(pedigree):
    got = _sections(pedigree, pedigree)["tetrachoric_by_generation"]
    gen = pedigree["generation"].to_numpy()
    liability = pedigree["liability1"].to_numpy()
    last = int(gen.max())
    pairs = PedigreeGraph.from_frame(pedigree).relationship_pairs(categories=["FS"])["FS"]
    keep = gen[pairs.first_rows] == last
    want = np.corrcoef(liability[pairs.first_rows[keep]], liability[pairs.second_rows[keep]])[0, 1]
    assert got[f"gen{last}"]["trait1"]["FS"]["liability_r"] == pytest.approx(want, abs=1e-9)


def test_a_sample_inside_its_pedigree_is_read_at_its_own_rows(pedigree):
    """The analysis sample is a shuffled subset of the analysis pedigree; unsampled ancestors still link pairs."""
    youngest = pedigree.filter(pl.col("generation") >= pedigree["generation"].max() - 1)
    sample = youngest.sample(fraction=1.0, shuffle=True, seed=7)
    got = _sections(sample, pedigree)
    for code in RELATIONSHIP_TYPES:
        want = _oracle(sample, pedigree, code, "affected1", "affected1")
        _assert_entry(got["tetrachoric"]["trait1"][code], want, code)
    # First cousins of the youngest generation meet at grandparents who are not sampled.
    assert got["tetrachoric"]["trait1"]["1C"]["n_pairs"] > 0
    # The SE pass reads each sampled row's trait at its pedigree row.
    frame = {c: pedigree[c].to_numpy() for c in ("id", "mother", "father", "twin", "sex")}
    trait = Trait(_on_pedigree(sample, pedigree, "affected1"), "binary")
    found = correlation(Pedigree(frame), trait, categories=list(RELATIONSHIP_TYPES), se=True)
    for code in RELATIONSHIP_TYPES:
        assert got["tetrachoric"]["trait1"][code]["se"] == pytest.approx(found.cell(code).primary.se, rel=1e-9), code


def test_same_person_entries_are_the_every_row_ones(pedigree):
    got = _sections(pedigree, pedigree)["cross_trait_tetrachoric"]
    want = compute_cross_trait_tetrachoric(pedigree, moments=_moments(pedigree, pedigree))
    assert got["same_person"] == want["same_person"]
    assert got["same_person_by_generation"] == want["same_person_by_generation"]


def test_no_generation_column_gives_no_generation_section(pedigree):
    frame = pedigree.drop("generation")
    got = _sections(frame, frame)
    assert got["tetrachoric_by_generation"] == {}
    assert got["cross_trait_tetrachoric"]["same_person_by_generation"] == {}
    assert got["tetrachoric"]["trait1"]["FS"]["r"] is not None


def test_a_constant_trait_gives_no_estimate(pedigree):
    frame = pedigree.with_columns(affected2=pl.lit(False))
    got = _sections(frame, frame)
    entry = got["tetrachoric"]["trait2"]["FS"]
    assert (entry["r"], entry["se"]) == (None, None)
    assert entry["n_pairs"] == got["tetrachoric"]["trait1"]["FS"]["n_pairs"] > 0
    assert got["cross_trait_tetrachoric"]["cross_person"]["FS"]["r"] is None


def test_an_entry_whose_pairs_the_se_pass_files_elsewhere_has_no_se():
    """Paternal half-sibs born a generation apart.

    The report files them under the first member's generation and pg-phenotype under none, so that
    generation's SE covers only its within-generation pairs and is not the entry's.
    """
    n = 400
    rng = np.random.default_rng(5)
    # Each father of the first n has a child in generation 1 and one in generation 2; each of the
    # next n has two children in generation 1. Every child has its own mother.
    fathers = np.arange(2 * n)
    children = 2 * n + np.arange(4 * n)
    child_father = np.r_[fathers[:n], fathers[:n], fathers[n:], fathers[n:]]
    child_generation = np.r_[np.ones(n), np.full(n, 2), np.ones(2 * n)]
    mothers = 6 * n + np.arange(4 * n)
    total = 10 * n
    liability = rng.normal(size=total)
    frame = pl.DataFrame(
        {
            "id": np.arange(total, dtype=np.int32),
            "mother": np.r_[np.full(2 * n, -1), mothers, np.full(4 * n, -1)].astype(np.int32),
            "father": np.r_[np.full(2 * n, -1), child_father, np.full(4 * n, -1)].astype(np.int32),
            "twin": np.full(total, -1, dtype=np.int32),
            "sex": np.r_[np.ones(2 * n), rng.integers(0, 2, 4 * n), np.zeros(4 * n)].astype(np.int8),
            "generation": np.r_[np.zeros(2 * n), child_generation, np.zeros(4 * n)].astype(np.int32),
            "affected1": liability > 0.3,
            "affected2": liability > 0.6,
            "liability1": liability,
            "liability2": liability,
        }
    )
    assert len(children) == 4 * n
    got = _sections(frame, frame)
    pooled = got["tetrachoric"]["trait1"]["PHS"]
    assert pooled["n_pairs"] == 2 * n
    assert pooled["se"] is not None
    # Generation 1 heads both kinds of pair; pg-phenotype's stratum holds the n within it.
    spanning = got["tetrachoric_by_generation"]["gen1"]["trait1"]["PHS"]
    assert spanning["n_pairs"] == 2 * n
    assert spanning["r"] == pooled["r"]
    assert spanning["se"] is None


def _sibships(n_families: int, size: int, seed: int) -> pl.DataFrame:
    """Unrelated two-parent families of *size* children whose liability shares a family effect of variance 0.5."""
    rng = np.random.default_rng(seed)
    n_parents, n_children = 2 * n_families, n_families * size
    family = np.repeat(np.arange(n_families), size)
    liability = np.r_[
        rng.normal(size=n_parents), np.sqrt(0.5) * (rng.normal(size=n_families)[family] + rng.normal(size=n_children))
    ]
    n = n_parents + n_children
    return pl.DataFrame(
        {
            "id": np.arange(n, dtype=np.int32),
            "mother": np.r_[np.full(n_parents, -1), 2 * family].astype(np.int32),
            "father": np.r_[np.full(n_parents, -1), 2 * family + 1].astype(np.int32),
            "twin": np.full(n, -1, dtype=np.int32),
            "sex": np.r_[np.tile([0, 1], n_families), rng.integers(0, 2, n_children)].astype(np.int8),
            "generation": np.r_[np.zeros(n_parents), np.ones(n_children)].astype(np.int32),
            "affected1": liability > 0.5,
            "affected2": liability > 0.8,
            "liability1": liability,
            "liability2": liability,
        }
    )


def _se_over_every_pair(frame: pl.DataFrame) -> float:
    """The clustered full-sib SE over the SE that counts every pair once and as independent."""
    moments = _moments(frame, frame)
    clustered = compute_pair_tetrachoric(frame, frame, moments=moments)["tetrachoric"]["trait1"]["FS"]["se"]
    return clustered / compute_tetrachoric(moments=moments)["trait1"]["FS"]["se"]


def test_se_matches_the_every_pair_se_when_pairs_share_nothing():
    # Two children per family: no two full-sib pairs share a member or a parent.
    assert _se_over_every_pair(_sibships(4000, 2, seed=1)) == pytest.approx(1.0, abs=0.03)


def test_se_grows_when_pairs_share_members():
    # Four children per family: its six full-sib pairs share members and both parents.
    assert _se_over_every_pair(_sibships(1500, 4, seed=2)) > 1.15
