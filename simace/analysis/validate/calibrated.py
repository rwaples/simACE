"""Calibrated tests: one rep's inputs, the registry entry, and the per-cell results (ADR 0028).

A calibrated test has a designed false-positive rate, so one rep's result is
one draw: each rep's ``validation.yaml`` holds its cells and no per-rep pass.
A cell is scored (observed, expected, SE, z; a test of the SE itself scores
an estimate and its SE, with no expected value or z), information (reported with the
reason it is not scored; it counts against coverage), or not applicable
(the quantity is degenerate in this rep, such as a residual with zero
variance; left out of the coverage count, ADR 0029 §4). The verdict is
decided across reps.

The registry also has a slot for an on-demand quality check, which keeps a
per-rep pass; no check needs one yet, so it has no type.
"""

from __future__ import annotations

__all__ = [
    "FAMILYWISE_ALPHA",
    "CalibratedTest",
    "RepInputs",
    "information_cell",
    "not_applicable_cell",
    "pearson_influence",
    "scored_cell",
    "section",
    "summarize",
]

from dataclasses import dataclass
from functools import cached_property
from statistics import NormalDist
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    import numpy as np
    import polars as pl

    from simace.simulation.params import SimulationParams

    from .verdict import SeCalibration, ZCalibration

#: Share of correct reps whose largest |z| exceeds the per-rep bound of :func:`summarize`.
FAMILYWISE_ALPHA = 0.05


@dataclass(frozen=True)
class RepInputs:
    """What a calibrated test may read of one rep; each file is read only when a test asks for it."""

    pedigree_path: Path
    #: The rep's ``report.yaml``; None when no requested check reads :attr:`report` or :attr:`sim`.
    report_path: Path | None
    seed: int
    #: ``run_phenotype``'s keyword arguments other than ``seed``.
    phenotype: Mapping[str, Any]
    #: The rep's ``mating.yaml``; None when no requested check reads :attr:`mating_log`.
    mating_path: Path | None = None

    @cached_property
    def pedigree(self) -> pl.DataFrame:
        """The rep's recorded pedigree (``pedigree.parquet``)."""
        from simace.core.cohort import read_pedigree

        return read_pedigree(self.pedigree_path)

    @cached_property
    def report(self) -> dict[str, Any]:
        """The rep's ``report.yaml``."""
        from simace.core.yaml_io import load_yaml

        if self.report_path is None:
            raise ValueError("this check reads the rep's report.yaml: pass it (--report)")
        return load_yaml(self.report_path)

    @cached_property
    def sim(self) -> SimulationParams:
        """The parameters the rep was built with, parsed from ``report.yaml``'s ``inputs.parameters``."""
        from simace.simulation.params import SimulationParams

        return SimulationParams.from_mapping(self.report["inputs"]["parameters"])

    @cached_property
    def mating_log(self) -> list[dict[str, Any]]:
        """The simulator's pairing record per mating iteration (``mating.yaml``, ADR 0032)."""
        from simace.simulation.assortment import read_mating_log

        if self.mating_path is None:
            raise ValueError("this check reads the pairing records: pass the rep's mating.yaml (--mating)")
        if not self.mating_path.exists():
            raise ValueError(
                f"{self.mating_path} is missing: the rep predates pairing records (ADR 0032); recompute it"
            )
        return read_mating_log(self.mating_path)


@dataclass(frozen=True)
class CalibratedTest:
    """One calibrated test: its name in ``validation.yaml``, a one-line description, its per-rep step, and its rule.

    ``per_rep`` returns the rep's section of ``validation.yaml``:
    ``{"scope", "cells": {name: cell}, "summary": {...}}``. ``rule`` decides
    the verdict across reps from those sections; with fewer than
    ``min_reps`` reps the verdict is ``insufficient``. ``cell_names`` lists
    every cell the test can report, in order: ``simace gather`` gives each a
    z column, so every row carries every column; it is empty for a test
    whose cells have no z. A test with ``own_page`` has its own atlas page;
    the other tests with a z share the calibrated-tests page.
    """

    name: str
    description: str
    per_rep: Callable[[RepInputs], dict[str, Any]]
    rule: ZCalibration | SeCalibration
    min_reps: int
    cell_names: Sequence[str]
    own_page: bool = False


def scored_cell(observed: float, expected: float, se: float, **stats: Any) -> dict[str, Any]:
    """A scored cell: its z is ``(observed − expected) / SE``."""
    return {
        "status": "scored",
        "observed": observed,
        "expected": expected,
        "se": se,
        "z": (observed - expected) / se,
        **stats,
    }


def information_cell(reason: str, **stats: Any) -> dict[str, Any]:
    """A cell reported for the record but not scored, with the reason."""
    return {"status": "information", "reason": reason, **stats}


def not_applicable_cell(reason: str, **stats: Any) -> dict[str, Any]:
    """A cell whose quantity is degenerate in this rep, with the reason: reported, and left out of coverage."""
    return {"status": "not_applicable", "reason": reason, **stats}


def summarize(cells: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """A rep's ``summary``: ``n_scored``, the largest ``|z|`` and the per-rep Bonferroni bound over the scored cells.

    ``z_bound = Φ⁻¹(1 − FAMILYWISE_ALPHA/(2K))`` over the ``K`` scored cells,
    which a correct rep exceeds with probability about ``FAMILYWISE_ALPHA``;
    both are None when no scored cell has a z (nothing scored, or
    cells of a test of an SE alone).
    """
    scored = [cell for cell in cells.values() if cell["status"] == "scored"]
    abs_z = [abs(cell["z"]) for cell in scored if "z" in cell]
    return {
        "n_scored": len(scored),
        "max_abs_z": max(abs_z) if abs_z else None,
        "z_bound": NormalDist().inv_cdf(1 - FAMILYWISE_ALPHA / (2 * len(abs_z))) if abs_z else None,
    }


def section(scope: str, cells: Mapping[str, dict[str, Any]], not_applicable: str | None = None) -> dict[str, Any]:
    """One rep's section of ``validation.yaml``: its scope, cells and summary, and why it does not apply when it does not."""
    out: dict[str, Any] = {"scope": scope, "cells": dict(cells), "summary": summarize(cells)}
    if not_applicable is not None:
        out["not_applicable"] = not_applicable
    return out


def pearson_influence(u: np.ndarray, v: np.ndarray, r: float) -> np.ndarray:
    """The Pearson correlation's delta-method influence values on ddof-0 standardized ``u`` and ``v``.

    ``ψ = u·v − r/2·(u² + v²)``; the caller sums them over its clusters (or rows) for the SE.
    """
    return u * v - r / 2 * (u**2 + v**2)
