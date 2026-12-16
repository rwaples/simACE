"""Tetrachoric correlations between relatives with a clustered SE, for Analyze's pairwise sections (ADR 0037).

:func:`compute_pair_tetrachoric` fills ``tetrachoric``,
``tetrachoric_by_generation``, ``tetrachoric_by_sex`` and
``cross_trait_tetrachoric``.

**r** is fitted on each entry's 2×2 table from the relationship moments, laid
out by the entry rule of pg-phenotype's Relative-Pair Correlation, so it is
that estimator's value and costs no pass over the pairs. A parent-offspring
pair enters once, offspring then parent. A symmetric category's pair enters
in both orders: its same-trait table is symmetric, so the fit has one
threshold, and its cross-trait table reads trait 1 of each member against
trait 2 of the other.

**se** is pg-phenotype's cluster sandwich
(:func:`pg_phenotype.relative_pairs.correlation` with ``se=True``): two pairs
are in one cluster when they share a member or their most recent common
ancestor (pg-phenotype ADR 0013), so a sibship of three or a person with
several relatives does not count as independent pairs. It needs two passes
over the pairs, one with generations as strata and one with sexes. ``se`` is
``None`` where pg-phenotype withholds it (a boundary fit), where its cell
does not hold the entry's pairs, and everywhere when either pass does not
fit pg-phenotype's memory budget (:data:`SE_MEMORY_BUDGET_BYTES`), which is
logged; after a refused first pass the second is not tried.
With ``pairwise_se="none"`` (``analysis.pairwise_se`` in a scenario) the
passes are skipped and every ``se`` is ``None``; ``r`` is the same.
``cross_trait_tetrachoric.pairwise_se`` says which SE all four sections
hold: ``"clustered"``, or ``"none"`` when it was not asked for or the pass
was refused.

Strata: a generation's entry holds the pairs whose first member (the
offspring of a parent-offspring pair) is in it; a sex's entry holds the pairs
whose members both have that sex, so ``MO`` has pairs only under ``female``
and ``FO`` only under ``male``. pg-phenotype files a symmetric pair under a
stratum only when both members are in it; the two rules give the same pairs
unless a symmetric pair spans two generations, and then the entry has no
``se``.

``cross_trait_tetrachoric.same_person`` and ``same_person_by_generation``
count one row per person and keep the every-row SE of
:func:`~simace.analysis.stats.correlations.same_person_tetrachoric`.
"""

from __future__ import annotations

__all__ = ["PAIRWISE_SE_CHOICES", "SE_MEMORY_BUDGET_BYTES", "PairwiseSe", "compute_pair_tetrachoric"]

import logging
from typing import TYPE_CHECKING, Any, Literal, get_args

import numpy as np
from pedigree_graph import RELATIONSHIPS
from pg_phenotype import Pedigree, ResourceError, Trait
from pg_phenotype.relative_pairs import DEFAULT_MEMORY_BUDGET_BYTES, correlation

from simace.core.numerics import finite_or_none
from simace.core.relationships import RELATIONSHIP_TYPES, SEX_LEVELS

from .correlations import MIN_PAIRS, report_generations, same_person_tetrachoric
from .moments import TRAITS, Stratum, select_levels
from .tetrachoric import tetrachoric_from_table

if TYPE_CHECKING:
    import pandas as pd
    import polars as pl
    from pedigree_graph import RelationshipMoments
    from pg_phenotype.relative_pairs import Cell, RelativePairCorrelation, StratumCell

    type _Frame = pd.DataFrame | pl.DataFrame

logger = logging.getLogger(__name__)

#: What ``analysis.pairwise_se`` may ask for: the clustered SE, or no SE and no pass.
type PairwiseSe = Literal["clustered", "none"]
PAIRWISE_SE_CHOICES: tuple[str, ...] = get_args(PairwiseSe.__value__)

#: The bound on each SE pass's per-cluster sums: pg-phenotype's default, 1 GiB.
SE_MEMORY_BUDGET_BYTES = DEFAULT_MEMORY_BUDGET_BYTES

#: Pedigree columns pg-phenotype reads beyond ``id``, ``mother`` and ``father``, when the frame has them.
_OPTIONAL_PEDIGREE_COLUMNS = ("twin", "sex")


def _sample_rows(df: _Frame, df_ped: _Frame) -> np.ndarray:
    """The row of *df_ped* holding each row of *df*, by ``id``."""
    ids, ped_ids = df["id"].to_numpy(), df_ped["id"].to_numpy()
    if len(ids) == len(ped_ids) and np.array_equal(ids, ped_ids):
        return np.arange(len(ids))
    order = np.argsort(ped_ids, kind="stable")
    return order[np.searchsorted(ped_ids[order], ids)]


class _SePasses:
    """The two clustered-SE passes over the sample's pairs; ``None`` for a pass that did not fit the budget or was not tried."""

    pooled: RelativePairCorrelation | None = None
    by_sex: RelativePairCorrelation | None = None

    def __init__(self, df: _Frame, df_ped: _Frame, pairwise_se: PairwiseSe) -> None:
        if pairwise_se == "none":
            return
        rows = _sample_rows(df, df_ped)

        def on_pedigree(column: str) -> np.ndarray:
            out = np.full(len(df_ped), np.nan)
            out[rows] = df[column].to_numpy().astype(np.float64)
            return out

        columns = ("id", "mother", "father", *(c for c in _OPTIONAL_PEDIGREE_COLUMNS if c in df_ped.columns))
        pedigree = Pedigree({c: df_ped[c].to_numpy() for c in columns})
        traits = [Trait(on_pedigree(f"affected{t}"), "binary") for t in TRAITS]

        def one_pass(stratum: str | None) -> RelativePairCorrelation | None:
            try:
                return correlation(
                    pedigree,
                    traits,
                    categories=list(RELATIONSHIP_TYPES),
                    stratum=None if stratum is None else on_pedigree(stratum),
                    se=True,
                    memory_budget_bytes=SE_MEMORY_BUDGET_BYTES,
                )
            except ResourceError as exc:
                if exc.code != "memory_budget_exceeded":
                    raise
                logger.warning("No clustered tetrachoric SE (%s strata): %s", stratum or "no", exc)
                return None

        pooled = one_pass("generation" if "generation" in df.columns else None)
        # A refused pass leaves no SE in any section, so the report's pairwise_se speaks for all four:
        # the second pass is not tried after a refusal, and its own refusal drops the first one's SEs.
        by_sex = None if pooled is None else one_pass("sex")
        if by_sex is not None:
            self.pooled, self.by_sex = pooled, by_sex

    @staticmethod
    def cell(found: RelativePairCorrelation | None, code: str, first_trait: int, second_trait: int) -> Cell | None:
        """The cell of *code* reading ``affected{first_trait}`` against ``affected{second_trait}``."""
        return None if found is None else found.cell(code, first_trait=first_trait - 1, second_trait=second_trait - 1)

    @staticmethod
    def stratum(cell: Cell | None, label: int) -> StratumCell | None:
        """The cell's stratum *label*; None when the pass has none."""
        return None if cell is None or cell.strata is None else cell.strata.get(label)


class _Tables:
    """One selection of the moments as the 2×2 tables the estimator fits, per category."""

    def __init__(self, moments: RelationshipMoments) -> None:
        self.stratum = Stratum(moments)
        self._raw: dict[tuple[int, int], np.ndarray] = {}

    def _first_by_second(self, first_trait: int, second_trait: int) -> np.ndarray:
        key = (first_trait, second_trait)
        if key not in self._raw:
            self._raw[key] = self.stratum.affection_table(first_trait, second_trait)
        return self._raw[key]

    def entry(
        self,
        code: str,
        first_trait: int,
        second_trait: int,
        cell: Cell | StratumCell | None,
        *,
        with_liability_r: bool = False,
    ) -> dict[str, Any]:
        """``{r, se, n_pairs[, liability_r]}`` of *code*; ``None`` values below ten pairs.

        *cell* is the SE pass's cell for the same pairs, or None without one.
        """
        i = self.stratum.index(code)
        n_pairs = int(self.stratum.n_pairs[i])
        entry: dict[str, Any] = {"r": None, "se": None, "n_pairs": n_pairs}
        if n_pairs >= MIN_PAIRS:
            table = self._first_by_second(first_trait, second_trait)[i]
            if RELATIONSHIPS[code].symmetric:
                table = table + self._first_by_second(second_trait, first_trait)[i].T
            r, _ = tetrachoric_from_table(int(table[1, 1]), int(table[1, 0]), int(table[0, 1]), int(table[0, 0]))
            entry["r"] = finite_or_none(r)
            if entry["r"] is not None and cell is not None and cell.n == n_pairs:
                entry["se"] = cell.primary.se
        if with_liability_r:
            liability_r = self.stratum.liability_r(first_trait)[i]
            entry["liability_r"] = float(liability_r) if n_pairs >= MIN_PAIRS else None
        return entry


def compute_pair_tetrachoric(
    df: _Frame, df_ped: _Frame, *, moments: RelationshipMoments, pairwise_se: PairwiseSe = "clustered"
) -> dict[str, Any]:
    """The four tetrachoric sections of the analysis sample, pairwise entries with the clustered SE.

    Args:
        df: The analysis sample with ``id``, ``sex``, ``affected1`` and
            ``affected2``; ``generation`` is optional.
        df_ped: The analysis pedigree, holding every row of *df*, with
            ``id``, ``mother`` and ``father``, and ``twin`` and ``sex`` when
            it has MZ twins or sexes.
        moments: Relationship moments of the sample.
        pairwise_se: ``"clustered"``, or ``"none"`` to skip the SE passes.

    Returns:
        ``tetrachoric`` and ``cross_trait_tetrachoric.cross_person`` entries
        ``{r, se, n_pairs}``; ``tetrachoric_by_generation`` (empty without a
        ``generation`` column) and ``tetrachoric_by_sex`` entries
        ``{r, se, n_pairs, liability_r}``. ``r`` is ``None`` below ten pairs
        or when a side is constant; ``se`` also as the module says.
        ``cross_trait_tetrachoric.pairwise_se`` is ``"clustered"`` or
        ``"none"``.
    """
    if pairwise_se not in PAIRWISE_SE_CHOICES:
        raise ValueError(f"pairwise_se must be one of {PAIRWISE_SE_CHOICES}, got {pairwise_se!r}")
    se = _SePasses(df, df_ped, pairwise_se)
    codes = list(RELATIONSHIP_TYPES)
    sample = _Tables(moments)
    generations = report_generations(df) if "generation" in df.columns else []
    by_generation = {gen: _Tables(select_levels(moments, first_generation=gen)) for gen in generations}
    by_sex = {sex: _Tables(select_levels(moments, first_sex=sex, second_sex=sex)) for sex, _ in SEX_LEVELS}
    return {
        "tetrachoric": {
            f"trait{t}": {code: sample.entry(code, t, t, se.cell(se.pooled, code, t, t)) for code in codes}
            for t in TRAITS
        },
        "tetrachoric_by_generation": {
            f"gen{gen}": {
                f"trait{t}": {
                    code: tables.entry(
                        code, t, t, se.stratum(se.cell(se.pooled, code, t, t), gen), with_liability_r=True
                    )
                    for code in codes
                }
                for t in TRAITS
            }
            for gen, tables in by_generation.items()
        },
        "cross_trait_tetrachoric": {
            **same_person_tetrachoric(df),
            "pairwise_se": "clustered" if se.pooled is not None else "none",
            "cross_person": {code: sample.entry(code, 1, 2, se.cell(se.pooled, code, 1, 2)) for code in codes},
        },
        "tetrachoric_by_sex": {
            label: {
                f"trait{t}": {
                    code: by_sex[sex].entry(
                        code, t, t, se.stratum(se.cell(se.by_sex, code, t, t), sex), with_liability_r=True
                    )
                    for code in codes
                }
                for t in TRAITS
            }
            for sex, label in SEX_LEVELS
        },
    }
