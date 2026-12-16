r"""Evidence for ADR 0037: the every-pair and the clustered tetrachoric SE against the spread of r across reps.

For every complete rep of each scenario in a folder, read the clustered
``r`` and ``se`` of the pooled sections from ``report.yaml`` (``tetrachoric``
and ``cross_trait_tetrachoric.cross_person``) and recompute the every-pair
ones the report held before issue #60, from the rep's pedigree and cohort.
Per scenario, trait combination and relationship category, the statistic is
the one the ``tetrachoric_se`` calibrated test decides on: the SD of ``r``
across reps over the root-mean-square ``se``, over the reps with at least 5
expected concordant affected pairs, and pooled over scenarios with each
scenario about its own mean. 1 means calibrated; above 1 the SE is too
small.

Two more tables read every cell of each rep's ``validation.yaml``
(``checks.tetrachoric_se``). The first gives the reason for the 5-pair
threshold: it bins the scenario cells by their mean expected concordant
affected pairs, and gives the share of reps that report an SE and the same
statistic over those reps, whether or not the cell applies. The second gives
each scenario's median of the statistic over its cells with at least 5
expected concordant pairs, whatever the sample's size.

Example::

    pixi run simace run se_calibration --jobs 8 --no-plots
    pixi run simace validate se_calibration --jobs 8 --no-plots
    pixi run python scripts/tetrachoric_se_study.py se_calibration --jobs 8
"""

import argparse
import statistics
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import stats

from simace.analysis.validate.tetrachoric_se import MIN_EXPECTED_CONCORDANT
from simace.analysis.validate.verdict import SpreadOverSe
from simace.cli.layout import RepArtifact, add_root_args, resolve_roots
from simace.cli.manifest import RepState
from simace.cli.stages import scenario_reps
from simace.cli.status import status_on_disk
from simace.config import load_scenarios

if TYPE_CHECKING:
    from pathlib import Path

#: Fewer applicable reps than this leave a scenario's cell out, as the calibrated test does.
MIN_CELL_REPS = 20


def _rep_cells(paths: tuple[Path, Path, Path]) -> dict[tuple[str, str], dict[str, Any]]:
    """One rep's pooled cells: ``{(estimator, cell): {r, se, expected_concordant}}``."""
    from pedigree_graph import PedigreeGraph

    from simace.analysis.stats.correlations import compute_cross_trait_tetrachoric, compute_tetrachoric
    from simace.analysis.stats.moments import relationship_moments_for
    from simace.analysis.stats.runner import PEDIGREE_REPORT_COLUMNS
    from simace.core.cohort import read_cohort, read_pedigree, selected_views
    from simace.core.trait_schema import hydrate_trait
    from simace.core.yaml_io import load_yaml

    report_path, pedigree_path, cohort_path = paths
    sample = load_yaml(report_path)["observed"]["analysis_sample"]
    views = selected_views(read_pedigree(pedigree_path, columns=PEDIGREE_REPORT_COLUMNS), read_cohort(cohort_path))
    df = hydrate_trait(views.trait, views.pedigree, kind="censored", columns=PEDIGREE_REPORT_COLUMNS)
    moments = relationship_moments_for(df, PedigreeGraph.from_frame(views.pedigree).view(ids=df["id"].to_numpy()))
    every_pair = {
        **compute_tetrachoric(moments=moments),
        "cross": compute_cross_trait_tetrachoric(df, moments=moments)["cross_person"],
    }
    clustered = {**sample["tetrachoric"], "cross": sample["cross_trait_tetrachoric"]["cross_person"]}
    prevalence = sample["prevalence"]
    rate = {
        "trait1": prevalence["trait1"] ** 2,
        "trait2": prevalence["trait2"] ** 2,
        "cross": prevalence["trait1"] * prevalence["trait2"],
    }
    out = {}
    for estimator, sections in (("every_pair", every_pair), ("clustered", clustered)):
        for traits, by_code in sections.items():
            for code, entry in by_code.items():
                out[estimator, f"{traits}_{code}"] = {
                    "r": entry["r"],
                    "se": entry["se"],
                    "expected_concordant": entry["n_pairs"] * rate[traits],
                }
    return out


#: Upper edges of the expected-concordant bins of the threshold table.
BIN_EDGES = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 200.0)


def _spread(reps: list[dict[str, Any]]) -> float | None:
    """A scenario cell's spread-over-SE over *reps*; None below ``MIN_CELL_REPS``."""
    if len(reps) < MIN_CELL_REPS:
        return None
    group = (np.array([rep["observed"] for rep in reps]), np.array([rep["se"] for rep in reps]))
    return SpreadOverSe((group,)).decide(0.05)[1]["sd"]


def _validation_tables(by_scenario: dict[str, list[Path]]) -> None:
    """Print every ``tetrachoric_se`` cell by its expected concordant pairs, then each scenario's median."""
    from simace.analysis.validate.on_demand import load_validation

    bins: dict[int, list[tuple[float, float | None, float | None]]] = defaultdict(list)
    medians: list[str] = []
    for scenario, paths in by_scenario.items():
        cells: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for path in paths:
            data = load_validation(path)
            if data is None or "tetrachoric_se" not in data["checks"]:
                print(f"\nno threshold table: {path} has no tetrachoric_se section; run `simace validate`")
                return
            for name, cell in data["checks"]["tetrachoric_se"]["cells"].items():
                cells[name].append(cell)
        for reps in cells.values():
            expected = statistics.fmean(rep["expected_concordant"] for rep in reps)
            if max(rep["n_pairs"] for rep in reps) == 0:
                continue
            with_se = [rep for rep in reps if rep.get("observed") is not None and rep.get("se") is not None]
            kurtosis = (
                float(stats.kurtosis([rep["observed"] for rep in with_se])) if len(with_se) >= MIN_CELL_REPS else None
            )
            bins[int(np.searchsorted(BIN_EDGES, expected, side="right"))].append(
                (len(with_se) / len(reps), _spread(with_se), kurtosis)
            )
        scored = [
            _spread(
                [
                    rep
                    for rep in reps
                    if rep["expected_concordant"] >= MIN_EXPECTED_CONCORDANT
                    and rep.get("observed") is not None
                    and rep.get("se") is not None
                ]
            )
            for reps in cells.values()
        ]
        scored = [sd for sd in scored if sd is not None]
        if scored:
            medians.append(f"  {scenario}: {len(scored)} cells, median {statistics.median(scored):.3f}")
    print("\nevery tetrachoric_se cell, by mean expected concordant affected pairs:")
    print(
        "  expected      cells  min share with SE  cells with SE in all reps  SD over SE min / median / max"
        "  mean excess kurtosis of r (SE)"
    )
    edges = (0.0, *BIN_EDGES, float("inf"))
    for i in sorted(bins):
        shares = [share for share, _, _ in bins[i]]
        sds = [sd for _, sd, _ in bins[i] if sd is not None]
        kurt = np.array([k for _, _, k in bins[i] if k is not None])
        tails = f"{kurt.mean():+.3f} ({kurt.std(ddof=1) / np.sqrt(len(kurt)):.3f})" if len(kurt) > 1 else "none"
        spread = f"{min(sds):.3f} / {statistics.median(sds):.3f} / {max(sds):.3f}" if sds else "none"
        print(
            f"  [{edges[i]:g}, {edges[i + 1]:g})".ljust(16)
            + f"{len(shares):5d}  {min(shares):17.2f}  {sum(share == 1 for share in shares):25d}  {spread}  {tails}"
        )
    print(
        f"\neach scenario's tetrachoric_se cells with at least {MIN_EXPECTED_CONCORDANT:g} expected concordant pairs "
        f"in at least {MIN_CELL_REPS} reps, whatever the sample's size; SD of r over rms SE:"
    )
    print("\n".join(medians))


def _groups(reps: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray] | None:
    """A scenario cell's ``(r, se)`` over its applicable reps; None when too few apply or one has no SE."""
    applicable = [rep for rep in reps if rep["expected_concordant"] >= MIN_EXPECTED_CONCORDANT]
    if len(applicable) < MIN_CELL_REPS or any(rep["r"] is None or rep["se"] is None for rep in applicable):
        return None
    return np.array([rep["r"] for rep in applicable]), np.array([rep["se"] for rep in applicable])


def _p(record: dict[str, Any], df: int) -> float:
    total = record["sd"] ** 2 * df
    return 2 * min(stats.chi2.cdf(total, df), stats.chi2.sf(total, df))


def main(argv: list[str] | None = None) -> None:
    """Print each estimator's spread-over-SE per scenario cell and pooled per cell."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", help="Folder under the results root, as in config/{folder}.yaml")
    parser.add_argument("--jobs", "-j", type=int, default=1)
    add_root_args(parser)
    args = parser.parse_args(argv)
    config_dir, layout = resolve_roots(args)

    jobs: list[tuple[str, tuple[Path, Path, Path]]] = []
    validations: dict[str, list[Path]] = defaultdict(list)
    for name, scenario in sorted(load_scenarios(config_dir).items()):
        if scenario.folder != args.folder:
            continue
        for rep in scenario_reps(scenario):
            if status_on_disk(rep, layout).state is RepState.COMPLETE:
                paths = tuple(
                    rep.path(layout, a) for a in (RepArtifact.REPORT, RepArtifact.PEDIGREE, RepArtifact.COHORT)
                )
                jobs.append((name, paths))
                validations[name].append(rep.path(layout, RepArtifact.VALIDATION))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(_rep_cells, [paths for _, paths in jobs], chunksize=4))

    cells: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for (scenario, _), rep_cells in zip(jobs, results, strict=True):
        for (estimator, cell), values in rep_cells.items():
            cells[estimator, cell, scenario].append(values)
    print(f"{len(jobs)} reps of {len({s for s, _ in jobs})} scenarios in {args.folder}")
    for estimator in ("every_pair", "clustered"):
        scenario_sd, scenario_p = [], []
        pooled: dict[str, list[tuple[np.ndarray, np.ndarray]]] = defaultdict(list)
        left_out = 0
        for (est, cell, _), reps in sorted(cells.items()):
            if est != estimator:
                continue
            group = _groups(reps)
            if group is None:
                left_out += 1
                continue
            _, record = SpreadOverSe((group,)).decide(0.05)
            scenario_sd.append(record["sd"])
            scenario_p.append(_p(record, len(group[0]) - 1))
            pooled[cell].append(group)
        pooled_sd, pooled_p = [], []
        for groups in pooled.values():
            _, record = SpreadOverSe(tuple(groups)).decide(0.05)
            pooled_sd.append(record["sd"])
            pooled_p.append(_p(record, sum(len(r) for r, _ in groups) - len(groups)))
        n_tests = len(scenario_sd) + len(pooled_sd)
        alpha = 0.05 / n_tests
        print(f"\n{estimator}: {len(scenario_sd)} scenario cells ({left_out} left out), {len(pooled_sd)} pooled cells")
        print(
            f"  scenario cells: SD over SE min {min(scenario_sd):.3f} median {statistics.median(scenario_sd):.3f} "
            f"max {max(scenario_sd):.3f}; above 1: {sum(sd > 1 for sd in scenario_sd)}"
        )
        print(
            f"  pooled cells:   SD over SE min {min(pooled_sd):.3f} median {statistics.median(pooled_sd):.3f} "
            f"max {max(pooled_sd):.3f}"
        )
        print(
            f"  at alpha 0.05/{n_tests} = {alpha:.2e}: {sum(p < alpha for p in scenario_p)} scenario cells and "
            f"{sum(p < alpha for p in pooled_p)} pooled cells fail"
        )
    _validation_tables(validations)


if __name__ == "__main__":
    main()
