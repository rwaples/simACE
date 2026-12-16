"""The per-rep ``run.yaml`` manifest, proof that a rep finished and with what, and the scenario ``plots/plots.yaml``.

``simace run`` writes ``run.yaml`` after every stage of the rep exits 0, and
deletes it before recomputing. A rep is complete only when its ``run.yaml``
names this scenario, rep, and seed, records the current values of the config
keys the rep's stages and ``params.yaml`` read, lists the current stages and
results layout (a rep from before ADR 0021 has none, so it reads stale), and
every output the rep declares exists with the size and content the manifest
recorded (a stage rerun by hand rewrites its output and so makes the rep
incomplete). An output whose mtime is the recorded one is taken as
unchanged without reading it; one whose mtime moved is compared by content
digest, because an NFS server re-stamps mtimes when the writing client gives
up its write delegation (issue #80). Only keys the current code reads are compared. The simace version that built the rep is recorded but never makes
it stale; ``simace ls`` shows it when it differs from the running version.
The platform that computed each stage (OS, CPU architecture, numeric package
versions, BLAS kernel) is recorded the same way and is never compared.

``plots/plots.yaml`` is written after a scenario's plot and atlas stages
exit 0. It fingerprints the ``run.yaml`` of every rep the plots were built
from and the atlas files it produced, so ``simace ls`` and the run summary
can say whether the plots are current, stale (a rep recomputed or not
plotted, an atlas gone), or absent.
"""

from __future__ import annotations

__all__ = [
    "LEGACY_VALUES",
    "Fingerprint",
    "Manifest",
    "PlotsState",
    "PlotsStatus",
    "RepState",
    "RepStatus",
    "changed_outputs",
    "fingerprints",
    "leave_platform_record",
    "manifest_params",
    "platform_record",
    "plots_status",
    "read_manifest",
    "recorded_stage_platforms",
    "recorded_stages",
    "rep_status",
    "source_ref",
    "take_platform_record",
    "unchanged",
    "write_manifest",
    "write_plots_manifest",
]

import copy
import hashlib
import platform
import subprocess
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from functools import cache
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

import simace
from simace.core.publish import publish
from simace.core.relationships import C_TRANSMISSION_KEYS
from simace.core.yaml_io import dump_yaml, load_yaml, to_native, yaml_loader
from simace.simulation.inbreeding_plan import DEFAULT_DEPTH
from simace.simulation.params import plan_for

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping


def manifest_params(resolved: Mapping[str, Any], keys: Iterable[str]) -> dict[str, Any]:
    """Return ``resolved`` restricted to ``keys``, in YAML-native form.

    ``keys`` are the config keys a rep's outputs depend on, so changing any
    other key (a fitACE-only setting, a new default) leaves finished reps
    complete.
    """
    kept = {key: resolved[key] for key in sorted(keys)}
    return yaml.load(yaml.dump(to_native(kept), Dumper=_SAFE_DUMPER), Loader=yaml_loader())


# libyaml's dumper when present: this round trip runs once per rep status check.
_SAFE_DUMPER: type = getattr(yaml, "CSafeDumper", yaml.SafeDumper)


#: A file's size, nanosecond mtime and content digest. An unchanged mtime settles a check without reading
#: the file; a moved one (an NFS server re-stamps mtimes, issue #80) falls back to the digest.
Fingerprint = dict[str, int | str]

#: Key of the content digest in a fingerprint; a fingerprint without it predates issue #80.
_DIGEST = "blake2b"


def _digest(path: Path) -> str:
    """The 128-bit BLAKE2b of ``path``'s content, as hex."""
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, lambda: hashlib.blake2b(digest_size=16)).hexdigest()


def fingerprints(paths: Iterable[Path]) -> dict[str, Fingerprint]:
    """Return ``{basename: {"size", "mtime_ns", "blake2b"}}`` for every path; each must exist."""
    out = {}
    for path in paths:
        st = path.stat()
        out[path.name] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, _DIGEST: _digest(path)}
    return out


def unchanged(recorded: Any, path: Path) -> bool:
    """Whether ``path`` still has the content ``recorded`` fingerprinted; a missing file has not.

    Equal size and mtime are taken as unchanged. With the size equal and the
    mtime moved, the content digest decides; a fingerprint without one (from
    before issue #80) counts as changed.
    """
    try:
        st = path.stat()
    except FileNotFoundError:
        return False
    if not isinstance(recorded, dict) or recorded.get("size") != st.st_size:
        return False
    if recorded.get("mtime_ns") == st.st_mtime_ns:
        return True
    return recorded.get(_DIGEST) is not None and recorded[_DIGEST] == _digest(path)


def changed_outputs(recorded: Mapping[str, Any], paths: Iterable[Path]) -> tuple[str, ...]:
    """Return the basenames of ``paths`` whose content differs from what ``recorded`` fingerprinted (absent counts)."""
    return tuple(path.name for path in paths if not unchanged(recorded.get(path.name), path))


@dataclass(frozen=True)
class Manifest:
    """What a finished rep was computed from."""

    scenario: str
    rep: int
    seed: int
    resolved: dict[str, Any]
    stages: list[str]
    layout: int


class RepState(StrEnum):
    """Whether a rep's outputs are usable as they stand.

    ``PARTIAL`` is a rep complete through fewer stages than were asked for
    (``simace run --until``); the missing stages can resume from it.
    """

    COMPLETE = "complete"
    PARTIAL = "partial"
    STALE = "stale"
    INCOMPLETE = "incomplete"
    ABSENT = "absent"


@dataclass(frozen=True)
class RepStatus:
    """A rep's state, why (the differing keys, or the missing outputs), and the simace version that built it.

    ``changes`` maps each differing key of a stale rep to its recorded and
    current values (``_MISSING`` when the manifest lacks the key).
    """

    state: RepState
    reasons: tuple[str, ...] = ()
    simace_version: str | None = None
    changes: dict[str, tuple[Any, Any]] = field(default_factory=dict)
    source: str | None = None
    #: How many different platforms the rep's stages are recorded to have run on; unrecorded stages count for none.
    platforms: int = 0

    def describe(self) -> str:
        """Return the reasons, with ``key: old -> new`` for each recorded change."""
        return ", ".join(
            f"{key}: {_short(self.changes[key][0])} -> {_short(self.changes[key][1])}" if key in self.changes else key
            for key in self.reasons
        )


_VALUE_WIDTH = 40


def _short(value: Any) -> str:
    if value is _MISSING:
        return "(absent)"
    if isinstance(value, dict | list):
        text = yaml.safe_dump(value, default_flow_style=True, width=float("inf")).strip()
    else:
        text = str(value)
    return text if len(text) <= _VALUE_WIDTH else text[: _VALUE_WIDTH - 1] + "…"


@cache
def source_ref() -> str | None:
    """Return ``git describe --tags --always --dirty`` for the checkout simace is imported from, or None.

    None for a wheel install or without git. Computed once per process.
    """
    try:
        done = subprocess.run(
            ["git", "-C", str(Path(simace.__file__).parent), "describe", "--tags", "--always", "--dirty"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except OSError, subprocess.TimeoutExpired:
        return None
    if done.returncode != 0:
        return None
    return done.stdout.strip() or None


#: Packages whose versions decide a rep's numbers, recorded in ``run.yaml``'s platform record.
_NUMERIC_PACKAGES = ("numpy", "scipy", "numba", "polars", "pedigree-graph", "pg-phenotype")


def platform_record() -> dict[str, Any]:
    """Return where this process computes: OS, CPU architecture, Python, the numeric packages, and the loaded BLAS.

    Informative only, never compared for staleness: a seed is deterministic
    in one environment, and the last bits of float64 output follow the BLAS
    kernel recorded here (ADR 0035). It describes the calling process and the
    BLAS libraries loaded in it so far, so each stage records its own, on the
    way out (:func:`leave_platform_record`): with pip wheels numpy and scipy
    can each load one, and ``simace run`` itself imports only numpy.

    Best effort, like :func:`source_ref`: a package whose version cannot be
    read is left out and ``blas`` is None when the loaded libraries cannot be
    read, because the record must never cost a rep its stage or its manifest.
    Computed once per process; each call returns its own copy.
    """
    return copy.deepcopy(_platform_record())


def leave_platform_record(path: str | Path) -> None:
    """Write this process's platform record to ``path``, where ``simace run`` asked a stage to leave it.

    Best effort: a record that cannot be written is one ``run.yaml`` lists as
    not recorded, never a failed stage.
    """
    with suppress(Exception):
        dump_yaml(platform_record(), path)


def take_platform_record(path: Path) -> dict[str, Any] | None:
    """Return the record a stage left at ``path`` and remove the file; None when there is no readable record."""
    try:
        record = load_yaml(path)
    except Exception:  # absent (the stage was killed, or wrote none), or not YAML
        record = None
    with suppress(OSError):
        path.unlink(missing_ok=True)
    return record if isinstance(record, dict) else None


@cache
def _platform_record() -> dict[str, Any]:
    packages = {}
    for name in _NUMERIC_PACKAGES:
        with suppress(Exception):  # not installed, or metadata with no Version field (KeyError)
            packages[name] = version(name)
    try:
        from threadpoolctl import threadpool_info

        blas = [
            {key: library[key] for key in ("internal_api", "version", "architecture") if library.get(key)}
            for library in threadpool_info()
            if library.get("user_api") == "blas"
        ]
    except Exception:  # whatever a broken or absent threadpoolctl raises
        blas = None
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "packages": packages,
        "blas": blas,
    }


def recorded_stage_platforms(recorded: Any) -> dict[str, dict[str, Any] | None]:
    """Return ``{stage: platform record}`` from a loaded ``run.yaml``; None for a stage listed as not recorded.

    A stage the manifest's ``platforms`` list does not name is absent, as is
    every stage of a manifest without the list.
    """
    entries = recorded.get("platforms") if isinstance(recorded, dict) else None
    by_stage: dict[str, dict[str, Any] | None] = {}
    for entry in entries if isinstance(entries, list) else ():
        if not isinstance(entry, dict) or not isinstance(entry.get("stages"), list):
            continue
        record = entry.get("platform") if isinstance(entry.get("platform"), dict) else None
        by_stage.update({stage: record for stage in entry["stages"] if isinstance(stage, str)})
    return by_stage


def _platform_count(recorded: Any) -> int:
    """How many different platforms the stages of a loaded ``run.yaml`` are recorded to have run on.

    Two records are one platform when they differ only in which BLAS
    libraries the stage had loaded: with pip wheels a stage that imports
    scipy lists a second OpenBLAS, which can name the CPU's kernel
    differently from numpy's. So a record whose kernels are among another's
    is the same platform. A kernel the other does not list is a second one.
    """
    records = [record for record in recorded_stage_platforms(recorded).values() if record is not None]
    keyed = [({key: value for key, value in record.items() if key != "blas"}, _kernels(record)) for record in records]
    platforms: list[tuple[dict[str, Any], set[tuple[str, str]]]] = []
    # Most kernels first, so each later record is compared with the fullest list of its platform.
    for rest, kernels in sorted(keyed, key=lambda item: -len(item[1])):
        if not any(rest == other and kernels <= known for other, known in platforms):
            platforms.append((rest, kernels))
    return len(platforms)


def _kernels(record: Mapping[str, Any]) -> set[tuple[str, str]]:
    """The ``(library, kernel)`` pairs of a platform record's BLAS list; empty when it has none."""
    blas = record.get("blas")
    if not isinstance(blas, list):
        return set()
    return {(str(lib.get("internal_api")), str(lib.get("architecture"))) for lib in blas if isinstance(lib, dict)}


def _grouped_platforms(
    stages: Iterable[str], stage_platforms: Mapping[str, Mapping[str, Any] | None]
) -> list[dict[str, Any]]:
    """One ``{"stages", "platform"}`` entry per different record, in the order of each record's first stage.

    A rep computed in one environment has one entry. ``platform`` is None
    for the stages with no record.
    """
    groups: list[dict[str, Any]] = []
    for stage in stages:
        record = stage_platforms.get(stage)
        record = copy.deepcopy(dict(record)) if record is not None else None
        group = next((g for g in groups if g["platform"] == record), None)
        if group is None:
            groups.append({"stages": [stage], "platform": record})
        else:
            group["stages"].append(stage)
    return groups


def write_manifest(
    path: Path,
    manifest: Manifest,
    outputs: Iterable[Path],
    stage_platforms: Mapping[str, Mapping[str, Any] | None] | None = None,
) -> None:
    """Publish ``run.yaml`` atomically, recording the fingerprint of every output the rep declares.

    ``stage_platforms`` maps a stage to the platform record its process left
    (:func:`take_platform_record`), or that an earlier run's manifest kept
    for it (:func:`recorded_stage_platforms`). ``platforms`` groups the rep's
    stages by record, so a rep whose stages ran on two hosts names both and
    says which stage ran where. A stage with no record is listed with
    ``platform: null``.
    """
    body = {
        "simace_version": simace.__version__,
        "source": source_ref(),
        "platforms": _grouped_platforms(manifest.stages, stage_platforms or {}),
        "scenario": manifest.scenario,
        "rep": manifest.rep,
        "seed": manifest.seed,
        "resolved": manifest.resolved,
        "stages": manifest.stages,
        **_inbreeding(manifest.resolved),
        "layout": manifest.layout,
        "outputs": fingerprints(outputs),
        "finished": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    with publish(path) as (tmp,):
        dump_yaml(body, tmp)


def _inbreeding(resolved: Mapping[str, Any]) -> dict[str, Any]:
    """The ``inbreeding`` record of a rep built through simulate: the plan the stage resolved (ADR 0033 §3-§4).

    The parent recomputes it with the stage's pure function, so it is
    informative only; staleness compares the ``resolved`` keys.
    """
    if "inbreeding_mode" not in resolved:
        return {}
    return {"inbreeding": plan_for(resolved).record()}


def read_manifest(path: Path) -> Any:
    """Return the loaded ``run.yaml`` at ``path``, or None when it does not exist."""
    return load_yaml(path) if path.exists() else None


def recorded_stages(recorded: Any) -> list[str] | None:
    """Return the stage names a loaded ``run.yaml`` records, or None when there is no such list."""
    stages = recorded.get("stages") if isinstance(recorded, dict) else None
    return stages if isinstance(stages, list) else None


def rep_status(recorded: Any, expected: Manifest, outputs: Iterable[Path]) -> RepStatus:
    """Compare a loaded ``run.yaml`` and the rep's ``outputs`` with what the rep would be built from now.

    A manifest that disagrees with ``expected``, or that records no output
    fingerprints, makes the rep stale, which ``simace run`` refuses without
    ``--force``. A matching manifest with an output missing or rewritten
    since the manifest makes it incomplete, which ``simace run`` recomputes.
    """
    if recorded is None:
        return RepStatus(RepState.ABSENT)
    if not isinstance(recorded, dict) or not isinstance(recorded.get("resolved"), dict):
        return RepStatus(RepState.STALE, ("run.yaml is not a manifest",))
    identity = {"scenario": expected.scenario, "rep": expected.rep, "seed": expected.seed}
    changes: dict[str, tuple[Any, Any]] = {
        key: (recorded.get(key, _MISSING), value) for key, value in identity.items() if recorded.get(key) != value
    }
    old, new = recorded["resolved"], expected.resolved
    changes.update(
        {key: (_recorded_value(old, key), new[key]) for key in sorted(new) if _recorded_value(old, key) != new[key]}
    )
    for key, value in (("stages", expected.stages), ("layout", expected.layout)):
        if recorded.get(key) != value:
            changes[key] = (recorded.get(key, _MISSING), value)
    if not isinstance(recorded.get("outputs"), dict):
        changes["outputs"] = (_MISSING, "fingerprints (run.yaml predates them)")
    built_by, source = recorded.get("simace_version"), recorded.get("source")
    platforms = _platform_count(recorded)
    if changes:
        return RepStatus(RepState.STALE, tuple(changes), built_by, changes, source, platforms)
    outputs = list(outputs)
    missing = tuple(output.name for output in outputs if not output.exists())
    if missing:
        reasons = tuple(f"{name} missing" for name in missing)
        return RepStatus(RepState.INCOMPLETE, reasons, built_by, source=source, platforms=platforms)
    changed = changed_outputs(recorded["outputs"], outputs)
    if changed:
        reasons = tuple(f"{name} changed" for name in changed)
        return RepStatus(RepState.INCOMPLETE, reasons, built_by, source=source, platforms=platforms)
    return RepStatus(RepState.COMPLETE, simace_version=built_by, source=source, platforms=platforms)


_MISSING = object()

#: Config keys added after reps were already being recorded, each with the value
#: every earlier rep was computed under. A ``run.yaml`` without the key compares
#: as this value, so adding a key with a behavior-preserving default leaves
#: finished reps complete. The C transmission coefficients are ADR 0025's, the
#: inbreeding mode and depth ADR 0033's.
LEGACY_VALUES: dict[str, Any] = {
    **dict.fromkeys(C_TRANSMISSION_KEYS, 0.0),
    "inbreeding_mode": "off",
    "inbreeding_depth": DEFAULT_DEPTH,
    # A rep from before the key holds the every-pair SE, not the clustered one.
    # Its report.yaml has no `pairwise_se` marker, so `tetrachoric_se` leaves it
    # out and says to recompute it (ADR 0037); nothing else read that SE.
    "pairwise_se": "clustered",
}


def _recorded_value(resolved: Mapping[str, Any], key: str) -> Any:
    """Return ``key`` from a recorded ``resolved`` block, its legacy value when absent, else ``_MISSING``."""
    return resolved.get(key, LEGACY_VALUES.get(key, _MISSING))


class PlotsState(StrEnum):
    """Whether a scenario's plots and atlas were built from its complete reps as they stand."""

    CURRENT = "current"
    STALE = "stale"
    ABSENT = "absent"


@dataclass(frozen=True)
class PlotsStatus:
    """A scenario's plot state and why it is not current."""

    state: PlotsState
    reasons: tuple[str, ...] = ()

    def describe(self) -> str:
        """Return ``current``, ``absent``, or ``stale (why, why)``."""
        return f"{self.state} ({', '.join(self.reasons)})" if self.reasons else str(self.state)


def _verdict_fingerprint(verdict: Path) -> Fingerprint | None:
    return fingerprints([verdict])[verdict.name] if verdict.exists() else None


def write_plots_manifest(path: Path, rep_manifests: Mapping[str, Path], outputs: Iterable[Path], verdict: Path) -> None:
    """Publish ``plots.yaml``: the fingerprint of each rep's ``run.yaml``, of the verdict, and of each atlas written.

    ``verdict`` is the scenario's ``validation_summary.yaml``, which the
    onset-τ page shows; None is recorded when there is none.
    """
    body = {
        "simace_version": simace.__version__,
        "source": source_ref(),
        "reps": {label: fingerprints([manifest])[manifest.name] for label, manifest in rep_manifests.items()},
        "verdict": _verdict_fingerprint(verdict),
        "outputs": fingerprints(outputs),
        "finished": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    with publish(path) as (tmp,):
        dump_yaml(body, tmp)


def plots_status(
    path: Path, rep_manifests: Mapping[str, Path], verdict: Path, not_complete: Iterable[str] = ()
) -> PlotsStatus:
    """Compare ``plots.yaml`` at ``path`` with the reps' ``run.yaml`` files and the scenario verdict now.

    ``rep_manifests`` maps every configured rep's label to its ``run.yaml``;
    ``not_complete`` names the reps that are not complete now, which make the
    plots stale even when their manifest is unchanged (an output rewritten by
    hand). A rep recomputed since, not plotted, or dropped from the
    configuration, a ``verdict`` written, changed or removed since, or an
    atlas file changed or gone, also makes them stale.
    """
    if not path.exists():
        return PlotsStatus(PlotsState.ABSENT)
    recorded = load_yaml(path)
    if not isinstance(recorded, dict) or not isinstance(recorded.get("reps"), dict):
        return PlotsStatus(PlotsState.STALE, ("plots.yaml is not a manifest",))
    reasons = [f"{label} not complete" for label in not_complete]
    for label, manifest in rep_manifests.items():
        if label in not_complete:
            continue
        if label not in recorded["reps"]:
            reasons.append(f"{label} not plotted")
        elif changed_outputs({manifest.name: recorded["reps"][label]}, [manifest]):
            reasons.append(f"{label} recomputed since")
    reasons.extend(f"{label} no longer configured" for label in recorded["reps"] if label not in rep_manifests)
    plotted = recorded.get("verdict")
    if plotted is None and verdict.exists():
        reasons.append(f"{verdict.name} written since")
    elif plotted is not None and not verdict.exists():
        reasons.append(f"{verdict.name} removed since")
    elif plotted is not None and not unchanged(plotted, verdict):
        reasons.append(f"{verdict.name} changed since")
    outputs = recorded.get("outputs") if isinstance(recorded.get("outputs"), dict) else {}
    for name in outputs:
        output = path.with_name(name)
        if not output.exists():
            reasons.append(f"{name} missing")
        elif changed_outputs(outputs, [output]):
            reasons.append(f"{name} changed")
    return PlotsStatus(PlotsState.STALE, tuple(reasons)) if reasons else PlotsStatus(PlotsState.CURRENT)
