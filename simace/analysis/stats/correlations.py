"""Pairwise relationship correlations, parent-offspring regressions, and h² estimators.

Covers liability/affected pair correlations, tetrachoric correlations across pair
types from their 2×2 tables (overall and cross-trait), midparent-offspring
regressions (overall, by sex, on affected status), the closed-form observed-scale
h² estimators derived from those correlations, and the mate-pair correlation
matrix. Analyze's tetrachoric sections, with their clustered SE, come from
:mod:`.pair_tetrachoric`.

The pair statistics read a :class:`~pedigree_graph.RelationshipMoments` table
from :func:`~simace.analysis.stats.moments.relationship_moments_for` (ADR
0020): exact pair counts, 2×2 affection tables and liability moments over
every pair, with no pair list. A generation stratum is the first member's
generation, which is the offspring for ``MO``/``FO`` and the lower receiver
row for the symmetric codes; same-sex strata read sex from both members.
"""

from __future__ import annotations

import math
from dataclasses import fields
from typing import TYPE_CHECKING, Any

import numpy as np
from pg_phenotype import Trait

from simace.analysis.mate_correlation import mate_correlation_matrix, mate_pedigree
from simace.analysis.midparent import midparent_offspring, stratum_line
from simace.core.numerics import finite_or_none
from simace.core.relationships import SEX_LEVELS

from .moments import Stratum
from .naive_h2 import NaiveH2, naive_h2
from .tetrachoric import tetrachoric_corr_se, tetrachoric_from_table

#: The relationship codes :func:`~simace.analysis.stats.naive_h2.naive_h2` reads.
_NAIVE_CODES = ("MZ", "FS", "MHS", "PHS", "1C")

if TYPE_CHECKING:
    import pandas as pd
    import polars as pl
    from pedigree_graph import RelationshipMoments
    from pg_phenotype import Pedigree
    from pg_phenotype.regression import Fit

    type _Frame = pd.DataFrame | pl.DataFrame

#: Fewer pairs than this in a category give no estimate.
MIN_PAIRS = 10
_PO_NULL = {"r": None, "r2": None, "slope": None, "intercept": None, "stderr": None, "n_pairs": 0}


def report_generations(df: _Frame) -> list[int]:
    """The last three generations of *df*, the ones the report stratifies by."""
    max_gen = int(df["generation"].to_numpy().max())
    return list(range(max(1, max_gen - 2), max_gen + 1))


def _tetrachoric_entry(table: np.ndarray, n_pairs: int) -> dict[str, Any]:
    """``{r, se, n_pairs}`` for one category's 2×2 *table*; ``None`` values below ten pairs."""
    entry: dict[str, Any] = {"r": None, "se": None, "n_pairs": int(n_pairs)}
    if n_pairs >= MIN_PAIRS:
        r, se = tetrachoric_from_table(int(table[1, 1]), int(table[1, 0]), int(table[0, 1]), int(table[0, 0]))
        entry["r"], entry["se"] = finite_or_none(r), finite_or_none(se)
    return entry


def compute_liability_correlations(*, moments: RelationshipMoments) -> dict[str, Any]:
    """Compute Pearson liability correlations per pair type and trait.

    Args:
        moments: Relationship moments of the sample.

    Returns:
        Dict keyed by ``trait1``/``trait2``, each mapping pair type to correlation
        or None below ten pairs.
    """
    stratum = Stratum(moments)
    n_pairs = stratum.n_pairs
    result = {}
    for trait_num in (1, 2):
        r = stratum.liability_r(trait_num)
        result[f"trait{trait_num}"] = {
            ptype: float(r[i]) if n_pairs[i] >= MIN_PAIRS else None for ptype, i in stratum.report_positions()
        }
    return result


def _phi(table: np.ndarray) -> float | None:
    """Pearson r on the {0, 1} affection indicators from their 2×2 *table*; None when a side is constant."""
    n11, n10, n01, n00 = (int(table[1, 1]), int(table[1, 0]), int(table[0, 1]), int(table[0, 0]))
    first_affected, first_not = n11 + n10, n01 + n00
    second_affected, second_not = n11 + n01, n10 + n00
    denominator = first_affected * first_not * second_affected * second_not
    if denominator == 0:
        return None
    return (n11 * n00 - n10 * n01) / math.sqrt(denominator)


def compute_affected_correlations(*, moments: RelationshipMoments) -> dict[str, Any]:
    """Compute Pearson correlations on binary affected status per pair type and trait.

    This is the phi coefficient — Pearson r on {0, 1} data — and is the input
    to observed-scale Falconer-style h² estimators (e.g. ``2·(r_MZ − r_FS)``).

    Args:
        moments: Relationship moments of the sample.

    Returns:
        Dict keyed by ``trait1``/``trait2``, each mapping pair type to phi r or
        None (if fewer than 10 pairs, or either side is constant).
    """
    stratum = Stratum(moments)
    n_pairs = stratum.n_pairs
    result = {}
    for trait_num in (1, 2):
        table = stratum.affection_table(trait_num)
        result[f"trait{trait_num}"] = {
            ptype: _phi(table[i]) if n_pairs[i] >= MIN_PAIRS else None for ptype, i in stratum.report_positions()
        }
    return result


def compute_tetrachoric(*, moments: RelationshipMoments) -> dict[str, Any]:
    """Compute tetrachoric correlations per pair type and trait from the pairs' 2×2 tables.

    Each pair enters once and counts as independent, so ``se`` ignores the
    people that pairs share. Analyze reports
    :func:`~simace.analysis.stats.pair_tetrachoric.compute_pair_tetrachoric`,
    whose SE is clustered; fitACE's observed-binary stats read this one.

    Args:
        moments: Relationship moments of the sample.

    Returns:
        Dict keyed by ``trait1``/``trait2``, each mapping pair type to
        ``{r, se, n_pairs}``.
    """
    stratum = Stratum(moments)
    n_pairs = stratum.n_pairs
    result = {}
    for trait_num in (1, 2):
        table = stratum.affection_table(trait_num)
        result[f"trait{trait_num}"] = {
            ptype: _tetrachoric_entry(table[i], n_pairs[i]) for ptype, i in stratum.report_positions()
        }
    return result


def same_person_tetrachoric(df: _Frame) -> dict[str, Any]:
    """The within-person tetrachoric correlation of trait 1 and trait 2, overall and per report generation.

    One row per person, so the every-row sandwich SE applies as it is.

    Args:
        df: Phenotype DataFrame with binary affection columns for both traits.

    Returns:
        ``same_person`` as ``{r, se, n}`` and ``same_person_by_generation``
        keyed by ``gen{N}`` (empty without a ``generation`` column; ``None``
        values below 50 rows).
    """
    a1 = df["affected1"].to_numpy().astype(bool)
    a2 = df["affected2"].to_numpy().astype(bool)
    r_sp, se_sp = tetrachoric_corr_se(a1, a2)
    by_gen: dict[str, Any] = {}
    if "generation" in df.columns:
        gen_arr = df["generation"].to_numpy()
        for gen in report_generations(df):
            mask = gen_arr == gen
            n_g = int(mask.sum())
            if n_g < 50:
                by_gen[f"gen{gen}"] = {"r": None, "se": None, "n": n_g}
                continue
            r_g, se_g = tetrachoric_corr_se(a1[mask], a2[mask])
            by_gen[f"gen{gen}"] = {"r": finite_or_none(r_g), "se": finite_or_none(se_g), "n": n_g}
    return {
        "same_person": {"r": finite_or_none(r_sp), "se": finite_or_none(se_sp), "n": len(df)},
        "same_person_by_generation": by_gen,
    }


def compute_cross_trait_tetrachoric(df: _Frame, *, moments: RelationshipMoments) -> dict[str, Any]:
    """Compute cross-trait tetrachoric correlations (trait 1 vs trait 2) from the pairs' 2×2 tables.

    Includes same-person, same-person-by-generation, and cross-person
    (across relationship pair types) correlations. Each cross-person pair
    enters once, the first member's trait 1 against the second's trait 2,
    and counts as independent; Analyze reports
    :func:`~simace.analysis.stats.pair_tetrachoric.compute_pair_tetrachoric`
    instead, and fitACE's observed-binary stats read this one.

    Args:
        df: Phenotype DataFrame with binary affection columns for both traits.
        moments: Relationship moments of the sample.

    Returns:
        Dict with keys ``same_person``, ``same_person_by_generation``,
        and ``cross_person``.
    """
    stratum = Stratum(moments)
    n_pairs = stratum.n_pairs
    table = stratum.affection_table(1, 2)
    return {
        **same_person_tetrachoric(df),
        "cross_person": {ptype: _tetrachoric_entry(table[i], n_pairs[i]) for ptype, i in stratum.report_positions()},
    }


def _po_entry(fit: Fit | None) -> dict[str, Any]:
    """``{r, r2, slope, intercept, stderr, n_pairs}`` for one midparent line; ``None`` values below ten children.

    ``fit`` is ``None`` for a stratum with no rows. ``n_pairs`` counts the
    children with both parents in the frame and every value present. ``stderr`` is the slope's OLS SE.
    """
    if fit is None:
        return dict(_PO_NULL)
    if fit.n < MIN_PAIRS or fit.slope is None:
        return {**_PO_NULL, "n_pairs": fit.n}
    return {
        "r": fit.r,
        "r2": fit.r2,
        "slope": fit.slope,
        "intercept": fit.intercept,
        "stderr": fit.se_ols,
        "n_pairs": fit.n,
    }


def compute_parent_offspring_corr(df: _Frame, pedigree: Pedigree) -> dict[str, Any]:
    """Compute midparent-offspring liability regression per generation and trait.

    Args:
        df: Phenotype DataFrame with liability, generation, and parent columns.
        pedigree: :func:`~simace.analysis.mate_correlation.mate_pedigree` of *df*.

    Returns:
        Dict keyed by ``trait1``/``trait2``, each containing per-generation
        regression stats (slope, r, r2, intercept, stderr, n_pairs).
    """
    if "generation" not in df.columns:
        return {}
    gen_arr = df["generation"].to_numpy()
    max_gen = int(gen_arr.max())
    result = {}
    for trait_num in [1, 2]:
        fits = midparent_offspring(pedigree, Trait(df[f"liability{trait_num}"].to_numpy(), "continuous"), gen_arr)
        result[f"trait{trait_num}"] = {f"gen{gen}": _po_entry(stratum_line(fits, gen)) for gen in range(1, max_gen + 1)}
    return result


def compute_parent_offspring_affected_corr(df: _Frame, pedigree: Pedigree) -> dict[str, Any]:
    """Compute pooled midparent-offspring regression on binary affected status.

    Regresses ``offspring.affected`` (0/1) on midparent affected status
    ``(mother.affected + father.affected) / 2`` (values in {0, 0.5, 1}),
    pooled across every individual whose parents are both in the
    DataFrame.  The regression slope is the observed-scale PO heritability
    estimator; under LTM it can be back-transformed to liability via
    Dempster-Lerner.

    Args:
        df: Phenotype DataFrame with ``id``, ``mother``, ``father``, and
            ``affected{1,2}`` columns.
        pedigree: :func:`~simace.analysis.mate_correlation.mate_pedigree` of *df*.

    Returns:
        Dict keyed ``trait1``/``trait2``, each with
        ``{slope, r, r2, intercept, stderr, n_pairs}``.  Values are None when
        fewer than 10 valid trios or midparent has zero variance.
    """
    result: dict[str, Any] = {}
    for trait_num in [1, 2]:
        aff_col = f"affected{trait_num}"
        if aff_col not in df.columns:
            result[f"trait{trait_num}"] = dict(_PO_NULL)
            continue
        fits = midparent_offspring(pedigree, Trait(df[aff_col].to_numpy(), "binary"))
        result[f"trait{trait_num}"] = _po_entry(fits.pooled.midparent)
    return result


def compute_parent_offspring_corr_by_sex(df: _Frame, pedigree: Pedigree) -> dict[str, Any]:
    """Compute midparent-offspring regression partitioned by offspring sex.

    Args:
        df: Phenotype DataFrame with liability, generation, sex, and parent columns.
        pedigree: :func:`~simace.analysis.mate_correlation.mate_pedigree` of *df*.

    Returns:
        Dict keyed by "female"/"male", each containing per-trait
        per-generation {slope, r, r2, intercept, stderr, n_pairs}.
    """
    if "generation" not in df.columns:
        return {}
    gen_arr = df["generation"].to_numpy()
    max_gen = int(gen_arr.max())
    sex_arr = df["sex"].to_numpy()
    # Any other sex would alias a neighbouring generation's code, so its rows get no stratum.
    stratum = np.where(np.isin(sex_arr, [0, 1]), 2.0 * gen_arr + sex_arr, np.nan)
    fits = {
        trait_num: midparent_offspring(pedigree, Trait(df[f"liability{trait_num}"].to_numpy(), "continuous"), stratum)
        for trait_num in [1, 2]
    }
    return {
        sex_label: {
            f"trait{trait_num}": {
                f"gen{gen}": _po_entry(stratum_line(fits[trait_num], 2 * gen + sex_val))
                for gen in range(1, max_gen + 1)
            }
            for trait_num in [1, 2]
        }
        for sex_val, sex_label in SEX_LEVELS
    }


def compute_observed_h2_estimators(
    affected_correlations: dict[str, Any],
    parent_offspring_affected_corr: dict[str, Any],
) -> dict[str, Any]:
    """Derive five naive observed-scale h² estimators from precomputed correlations.

    Reads from affected-status correlations (phi r per relationship type) and
    parent-offspring affected-status regression slopes.
    Each estimator is a closed-form combination that, under a liability-threshold
    model, is an unbiased estimator of ``h²_liab · z(K)²/(K(1−K))`` — i.e. the
    observed-scale h² — where K is the affected-status prevalence.

    Args:
        affected_correlations: Per-trait affected-status correlations by
            relationship type.
        parent_offspring_affected_corr: Per-trait parent-offspring regression
            on binary affected status.

    Returns:
        Dict keyed ``trait1``/``trait2``, each mapping estimator name to a
        float or None: ``{falconer, sibs, po, hs, cousins}``.
    """
    aff = affected_correlations or {}
    po_all = parent_offspring_affected_corr or {}

    def _nan(value: Any) -> float:
        return math.nan if value is None else float(value)

    result: dict[str, Any] = {}
    for trait_num in [1, 2]:
        key = f"trait{trait_num}"
        rs = aff.get(key, {}) or {}
        po_entry = po_all.get(key, {}) or {}
        # The report marks a missing correlation None; naive_h2 marks it NaN.
        est = naive_h2({code: _nan(rs.get(code)) for code in _NAIVE_CODES}, _nan(po_entry.get("slope")))
        result[key] = {f.name: finite_or_none(getattr(est, f.name)) for f in fields(NaiveH2)}
    return result


def compute_mate_correlation(df: _Frame) -> dict:
    """Compute the 2x2 Pearson correlation matrix of mated pairs' liabilities.

    ``matrix[i][j]`` correlates the mothers' ``liability{i+1}`` with the
    fathers' ``liability{j+1}``. Each unique (mother, father) pair with both
    parents in ``df`` is counted once (not weighted by offspring).
    """
    matrix, n_pairs = mate_correlation_matrix(mate_pedigree(df), df, ["liability1", "liability2"])
    return {"matrix": matrix.tolist(), "n_pairs": n_pairs}
