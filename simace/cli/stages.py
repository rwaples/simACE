"""The per-rep stage sequence ``simace run`` executes, as argv builders.

Each stage is one ``simace <stage>`` subprocess. Its argv is built from the
resolved flat scenario dict and the :class:`~simace.cli.layout.Layout`, so a
dry run prints exactly what a real run executes.
"""

from __future__ import annotations

__all__ = [
    "PARAMS_YAML_KEYS",
    "REP_LAYOUT",
    "REP_OUTPUTS",
    "REP_PARAM_KEYS",
    "RETIRED_OUTPUTS",
    "STAGES",
    "ResolvedRep",
    "Stage",
    "atlas_argv",
    "plot_argv",
    "rep_param_keys",
    "scenario_reps",
]

import inspect
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import yaml

from simace.cli.layout import RepArtifact
from simace.config import NULLABLE_KEYS
from simace.core.cli_base import ASCERTAIN_KEYS, CENSOR_KEYS
from simace.core.relationships import C_TRANSMISSION_KEYS

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping
    from pathlib import Path

    from simace.cli.layout import Layout
    from simace.config import Scenario


@dataclass(frozen=True)
class ResolvedRep:
    """One replicate of one scenario, with its resolved flat parameters."""

    folder: str
    scenario: str
    rep: int
    params: Mapping[str, Any]

    @property
    def seed(self) -> int:
        """The replicate seed, ``seed + rep - 1``."""
        return int(self.params["seed"]) + self.rep - 1

    def dir(self, layout: Layout) -> Path:
        """Return this rep's results directory."""
        return layout.rep_dir(self.folder, self.scenario, self.rep)

    def path(self, layout: Layout, artifact: RepArtifact) -> Path:
        """Return the path of one of this rep's artifacts."""
        return layout.rep(self.folder, self.scenario, self.rep, artifact)

    def log(self, layout: Layout, stage: str) -> Path:
        """Return the log path of one of this rep's stages."""
        return layout.log(self.folder, self.scenario, self.rep, stage)


def scenario_reps(scenario: Scenario) -> list[ResolvedRep]:
    """Every rep of ``scenario``, ``rep1`` first."""
    return [ResolvedRep(scenario.folder, scenario.name, r, scenario.flat) for r in range(1, scenario.replicates + 1)]


@dataclass(frozen=True)
class Stage:
    """A per-rep stage: its subcommand, the config keys it reads, the files it publishes, and its argv.

    ``reads_params`` marks a stage that reads ``params.yaml``, whose outputs
    then depend on every :data:`PARAMS_YAML_KEYS` key too. ``kernel_threads``
    marks a stage with parallel numba kernels, which gets its share of the
    cores under ``--jobs`` instead of one thread (ADR 0033 §7).
    """

    name: str
    keys: tuple[str, ...]
    outputs: tuple[RepArtifact, ...]
    argv: Callable[[ResolvedRep, Layout], list[str]]
    reads_params: bool = False
    kernel_threads: bool = False


_SIMULATE_KEYS = (
    "N",
    "G_ped",
    "G_sim",
    "mating_model",
    "mating_lambda",
    "p_mztwin",
    "A1",
    "C1",
    "E1",
    "A2",
    "C2",
    "E2",
    "rA",
    "rC",
    "rE",
    "assort1",
    "assort2",
    "assort_matrix",
    *C_TRANSMISSION_KEYS,
    "inbreeding_mode",
    "inbreeding_depth",
)
_PHENOTYPE_KEYS = (
    "G_pheno",
    "standardize",
    "phenotype_model1",
    "beta1",
    "beta_sex1",
    "phenotype_params1",
    "phenotype_model2",
    "beta2",
    "beta_sex2",
    "phenotype_params2",
)
_COHORT_KEYS = (*_PHENOTYPE_KEYS, *CENSOR_KEYS, *ASCERTAIN_KEYS)
_ANALYZE_KEYS = ("censor_age", "gen_censoring", "max_degree", "pairwise_se", "case_ascertainment_ratio")


def _params_yaml_keys() -> tuple[str, ...]:
    from simace.simulation.emit_params import emit_params

    return tuple(name for name in inspect.signature(emit_params).parameters if name not in ("seed", "rep"))


#: Config keys ``params.yaml`` echoes: every ``emit_params`` argument but the per-rep seed and rep.
PARAMS_YAML_KEYS: tuple[str, ...] = _params_yaml_keys()


def _json(value: Any) -> str:
    return json.dumps(value)


def _yaml(value: Any) -> str:
    return yaml.safe_dump(value, default_flow_style=True, width=float("inf"), sort_keys=False).strip()


def _flags(values: Mapping[str, Any], encode: Mapping[str, Callable[[Any], str]] | None = None) -> list[str]:
    """Turn ``{flat_key: value}`` into ``--flat-key value`` pairs, skipping ``None`` for :data:`NULLABLE_KEYS`.

    Flag names follow the stage CLIs' convention of the flat key with ``_``
    replaced by ``-``. Values print with ``str`` (exact for floats) unless
    ``encode`` names a structured encoder for that key.
    """
    encode = encode or {}
    argv: list[str] = []
    for key, value in values.items():
        if value is None:
            if key not in NULLABLE_KEYS:
                raise ValueError(f"{key} is null; only {sorted(NULLABLE_KEYS)} may be")
            continue
        argv += [f"--{key.replace('_', '-')}", encode.get(key, str)(value)]
    return argv


def _pick(rep: ResolvedRep, *keys: str) -> dict[str, Any]:
    return {key: rep.params[key] for key in keys}


def _generation_map_or_scalar(value: Any) -> str:
    return _json(value) if isinstance(value, dict) else str(value)


def _simulate(rep: ResolvedRep, layout: Layout) -> list[str]:
    values = {"seed": rep.seed, **_pick(rep, *_SIMULATE_KEYS)}
    encode = {
        "E1": _generation_map_or_scalar,
        "E2": _generation_map_or_scalar,
        "assort1": _generation_map_or_scalar,
        "assort2": _generation_map_or_scalar,
        "assort_matrix": _json,
    }
    return [
        *_flags(values, encode),
        "--output-pedigree",
        str(rep.path(layout, RepArtifact.PEDIGREE)),
        "--output-mating",
        str(rep.path(layout, RepArtifact.MATING)),
    ]


def _cohort(rep: ResolvedRep, layout: Layout) -> list[str]:
    values = {"seed": rep.seed, **_pick(rep, *_COHORT_KEYS)}
    encode = {"phenotype_params1": _yaml, "phenotype_params2": _yaml, "gen_censoring": _json}
    return [
        "--pedigree",
        str(rep.path(layout, RepArtifact.PEDIGREE)),
        "--output-cohort",
        str(rep.path(layout, RepArtifact.COHORT)),
        "--output-phenotyped-population",
        str(rep.path(layout, RepArtifact.PHENOTYPED_POPULATION)),
        *_flags(values, encode),
    ]


def _analyze(rep: ResolvedRep, layout: Layout) -> list[str]:
    values = {
        "seed": rep.seed,
        **_pick(rep, *_ANALYZE_KEYS),
        "folder": rep.folder,
        "scenario": rep.scenario,
        "rep": rep.rep,
    }
    return [
        "--pedigree",
        str(rep.path(layout, RepArtifact.PEDIGREE)),
        "--params",
        str(rep.path(layout, RepArtifact.PARAMS)),
        "--cohort",
        str(rep.path(layout, RepArtifact.COHORT)),
        "--phenotyped-population",
        str(rep.path(layout, RepArtifact.PHENOTYPED_POPULATION)),
        "--report-output",
        str(rep.path(layout, RepArtifact.REPORT)),
        "--plot-payload-output",
        str(rep.path(layout, RepArtifact.PLOT_PAYLOAD)),
        "--samples-output",
        str(rep.path(layout, RepArtifact.PLOTTING_SAMPLE)),
        *_flags(values, {"gen_censoring": _json}),
    ]


STAGES: tuple[Stage, ...] = (
    Stage("simulate", _SIMULATE_KEYS, (RepArtifact.PEDIGREE, RepArtifact.MATING), _simulate, kernel_threads=True),
    Stage("cohort", _COHORT_KEYS, (RepArtifact.COHORT, RepArtifact.PHENOTYPED_POPULATION), _cohort),
    Stage(
        "analyze",
        _ANALYZE_KEYS,
        (RepArtifact.REPORT, RepArtifact.PLOT_PAYLOAD, RepArtifact.PLOTTING_SAMPLE),
        _analyze,
        reads_params=True,
    ),
)


def rep_param_keys(stages: Iterable[Stage]) -> frozenset[str]:
    """Return the config keys the outputs of a rep built through ``stages`` depend on."""
    stages = tuple(stages)
    params = PARAMS_YAML_KEYS if any(stage.reads_params for stage in stages) else ()
    return frozenset({"seed", *params, *(k for stage in stages for k in stage.keys)})


#: Every config key a complete rep's outputs depend on. A rep is stale only when one of these changes.
REP_PARAM_KEYS: frozenset[str] = rep_param_keys(STAGES)

#: Every file a rep's recompute writes, and so every file it clears first.
REP_OUTPUTS: tuple[RepArtifact, ...] = (
    RepArtifact.RUN_MANIFEST,
    RepArtifact.PARAMS,
    RepArtifact.TIMING,
    *(out for s in STAGES for out in s.outputs),
)

#: Files an earlier results layout wrote into a rep directory; a recompute removes them too.
RETIRED_OUTPUTS: tuple[str, ...] = (
    "pedigree.full.parquet",
    "trait.parquet",
    "trait.raw.parquet",
    "trait.full.parquet",
)

#: The results layout a rep's ``run.yaml`` records; mirrors :data:`simace.core.cohort.LAYOUT`,
#: kept separate so ``simace run``, ``ls``, and ``show`` do not import polars.
REP_LAYOUT = 2

# Scenario keys the atlas title page needs that params.yaml does not carry.
# max_degree is deliberately absent: rep1/params.yaml owns the extraction depth.
_ATLAS_META_KEYS = (
    "replicates",
    "folder",
    "standardize",
    "beta1",
    "beta_sex1",
    "phenotype_model1",
    "phenotype_params1",
    "beta2",
    "beta_sex2",
    "phenotype_model2",
    "phenotype_params2",
    "censor_age",
    "gen_censoring",
    "death_scale",
    "death_rho",
    "G_pheno",
    "N_sample",
    "dropout_rate",
    "case_ascertainment_ratio",
)


def validate_argv(rep: ResolvedRep, layout: Layout, checks: Iterable[str], source: str | None) -> list[str]:
    """Return the per-rep ``simace validate --checks ...`` argv: the rep's pedigree, report and pairing records, the cohort stage's phenotype flags and seed.

    ``source`` is the parent's ``git describe``, so every rep of one invocation records the same build.
    """
    values = {"seed": rep.seed, **_pick(rep, *_PHENOTYPE_KEYS)}
    return [
        "--pedigree",
        str(rep.path(layout, RepArtifact.PEDIGREE)),
        "--report",
        str(rep.path(layout, RepArtifact.REPORT)),
        "--mating",
        str(rep.path(layout, RepArtifact.MATING)),
        "--checks",
        *checks,
        "--output",
        str(rep.path(layout, RepArtifact.VALIDATION)),
        *_flags(values, {"phenotype_params1": _yaml, "phenotype_params2": _yaml}),
        *(["--source", source] if source else []),
    ]


def _each_rep(reps: list[ResolvedRep], layout: Layout, artifact: RepArtifact) -> list[str]:
    return [str(rep.path(layout, artifact)) for rep in reps]


def plot_argv(reps: list[ResolvedRep], layout: Layout) -> list[str]:
    """Return the ``simace plot`` argv over every rep of one scenario."""
    first = reps[0]
    values = {**_pick(first, "censor_age", "gen_censoring"), "plot_format": first.params["plot_format"]}
    return [
        "--report",
        *_each_rep(reps, layout, RepArtifact.REPORT),
        "--plot-payload",
        *_each_rep(reps, layout, RepArtifact.PLOT_PAYLOAD),
        "--samples",
        *_each_rep(reps, layout, RepArtifact.PLOTTING_SAMPLE),
        "--validation",
        *_each_rep(reps, layout, RepArtifact.VALIDATION),
        "--verdict",
        str(layout.scenario_verdict(first.folder, first.scenario)),
        "--output-dir",
        str(layout.scenario_plots(first.folder, first.scenario)),
        *_flags(values, {"gen_censoring": _json}),
    ]


def atlas_argv(reps: list[ResolvedRep], layout: Layout, atlas_format: str) -> list[str]:
    """Return the ``simace atlas`` argv over every rep of one scenario."""
    first = reps[0]
    meta = {
        **_pick(first, *_ATLAS_META_KEYS),
        "scenario": first.scenario,
        "plot_format": first.params["plot_format"],
    }
    plots = layout.scenario_plots(first.folder, first.scenario)
    return [
        "--plot-dir",
        str(plots),
        "--params",
        str(first.path(layout, RepArtifact.PARAMS)),
        "--meta",
        _yaml(meta),
        "--report",
        *_each_rep(reps, layout, RepArtifact.REPORT),
        "--plot-payload",
        *_each_rep(reps, layout, RepArtifact.PLOT_PAYLOAD),
        "--output",
        str(plots / f"atlas.{atlas_format}"),
    ]
