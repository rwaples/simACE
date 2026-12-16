"""The tetrachoric SE calibrated test: do the pairwise sections' SEs match the spread of r across reps (ADR 0037).

:func:`run_tetrachoric_se` copies each pairwise tetrachoric entry of the
rep's ``report.yaml`` (``observed.analysis_sample``) into a cell: its ``r``
and its clustered ``se``. A cell has no expected value. The verdict's rule,
:class:`~.verdict.SeCalibration`, compares the spread of ``r`` across a
scenario's reps with the SEs.

Cells, one per relationship category ``{code}``:

- ``trait{t}_{code}``: ``tetrachoric``;
- ``gen{g}_trait{t}_{code}``: ``tetrachoric_by_generation``;
- ``{sex}_trait{t}_{code}``: ``tetrachoric_by_sex``;
- ``cross_{code}``: ``cross_trait_tetrachoric.cross_person``.

The within-person sections are not pairwise and are left out.

The test does not apply to a rep whose analysis sample has fewer than
:data:`MIN_SAMPLE` individuals, the size of the samples its acceptance
passed on. In smaller samples the sandwich SE reads low in some cells and
the test fails correct simulations (ADR 0037). Every cell of such a rep is
not applicable, and a scenario whose reps all are leaves the verdict.

It does not apply either to a rep whose report holds no clustered SE:
``cross_trait_tetrachoric.pairwise_se`` is ``"none"`` when Analyze's SE pass
did not fit its memory budget, and absent from a report written before the
clustered SE, whose ``se`` counts every pair as independent.

A cell is not applicable in a rep with fewer than
:data:`MIN_EXPECTED_CONCORDANT` expected concordant affected pairs,
``n_pairs · K_a · K_b`` from the sample prevalences ``K`` of its two traits
(the generation's for a by-generation cell, the sample's otherwise). Below
5 some reps report no SE, and from 5 to 20 the estimate across reps is
heavier-tailed than a normal, which the verdict's χ² bound assumes. An
applicable cell with no ``r`` or no ``se`` is information and counts against
coverage.
"""

from __future__ import annotations

__all__ = ["MIN_EXPECTED_CONCORDANT", "MIN_SAMPLE", "run_tetrachoric_se"]

from typing import TYPE_CHECKING, Any

from .calibrated import information_cell, not_applicable_cell, section

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from .calibrated import RepInputs

SCOPE = "analysis_sample"

#: Fewer expected concordant affected pairs than this leave a cell not applicable.
MIN_EXPECTED_CONCORDANT = 20.0

#: Fewer individuals in the analysis sample than this leave the rep's whole test not applicable.
MIN_SAMPLE = 60_000


def _entries(sample: Mapping[str, Any]) -> Iterator[tuple[str, Mapping[str, Any], float]]:
    """Each pairwise entry as ``(cell name, entry, K_a · K_b)``."""
    prevalence = sample["prevalence"]
    by_generation = prevalence.get("by_generation") or {}
    for trait in ("trait1", "trait2"):
        k = prevalence[trait]
        for code, entry in sample["tetrachoric"][trait].items():
            yield f"{trait}_{code}", entry, k * k
        # report.yaml drops an empty table: a sample with one generation has no by-generation section.
        for gen, by_trait in (sample.get("tetrachoric_by_generation") or {}).items():
            k_gen = (by_generation.get(int(gen.removeprefix("gen"))) or prevalence)[trait]
            for code, entry in by_trait[trait].items():
                yield f"{gen}_{trait}_{code}", entry, k_gen * k_gen
        for sex, by_trait in sample["tetrachoric_by_sex"].items():
            for code, entry in by_trait[trait].items():
                yield f"{sex}_{trait}_{code}", entry, k * k
    for code, entry in sample["cross_trait_tetrachoric"]["cross_person"].items():
        yield f"cross_{code}", entry, prevalence["trait1"] * prevalence["trait2"]


def _whole_rep_reason(report: Mapping[str, Any]) -> str | None:
    """Why the test does not apply to the rep at all, or None when it does."""
    kind = report["observed"][SCOPE]["cross_trait_tetrachoric"].get("pairwise_se")
    if kind is None:
        return "report.yaml predates the clustered SE: recompute the rep"
    if kind != "clustered":
        return "report.yaml has no clustered SE: the SE pass did not fit its memory budget"
    n_sample = report["scopes"][SCOPE]["n_individuals"]
    if n_sample < MIN_SAMPLE:
        return f"analysis sample of {n_sample} individuals < {MIN_SAMPLE}"
    return None


def _cell(entry: Mapping[str, Any], concordance_rate: float, whole_rep: str | None) -> dict[str, Any]:
    stats = {
        "observed": entry["r"],
        "se": entry["se"],
        "n_pairs": entry["n_pairs"],
        "expected_concordant": entry["n_pairs"] * concordance_rate,
    }
    if whole_rep is not None:
        return not_applicable_cell(whole_rep, **stats)
    if stats["expected_concordant"] < MIN_EXPECTED_CONCORDANT:
        reason = f"fewer than {MIN_EXPECTED_CONCORDANT:g} expected concordant affected pairs"
        return not_applicable_cell(reason, **stats)
    if entry["r"] is None or entry["se"] is None:
        return information_cell(f"report.yaml has no {'r' if entry['r'] is None else 'se'}", **stats)
    return {"status": "scored", **stats}


def run_tetrachoric_se(inputs: RepInputs) -> dict[str, Any]:
    """Copy the rep's pairwise tetrachoric ``r`` and ``se`` into cells.

    Returns:
        ``{"scope", "cells", "summary"}``, and ``not_applicable`` when the
        test does not apply to the rep; a cell holds ``observed`` (``r``),
        ``se``, ``n_pairs`` and ``expected_concordant``.
    """
    whole_rep = _whole_rep_reason(inputs.report)
    cells = {name: _cell(entry, rate, whole_rep) for name, entry, rate in _entries(inputs.report["observed"][SCOPE])}
    return section(SCOPE, cells, whole_rep)
