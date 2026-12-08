"""The real ``simace run`` rep lifecycle does what the ``RepLifecycle.tla`` model assumes.

The model lives in the private companion repo ``external/formal-validate``
(``models/rep_lifecycle/``). TLC checks the model, not the code; these tests pin
each model action to the code it stands for. When one fails, the code no longer
matches the model: update the model (or the code), rerun ``pixi run
rep-lifecycle`` in ``external/formal-validate``, and move the sync commit in its
``.agents/skills/rep-lifecycle/SKILL.md``.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import simace.cli.launch as launch_mod
import simace.cli.run as run_mod
from simace.cli.layout import Layout, RepArtifact
from simace.cli.manifest import RepState, RepStatus, write_manifest
from simace.cli.stages import REP_OUTPUTS, STAGES, ResolvedRep
from simace.cli.status import expected_manifest, rep_outputs, status_on_disk
from tests.cli.test_run import REPO_CONFIG, TINY, _rep, _run

#: Files the model leaves out (RepLifecycle.tla header).
_UNMODELLED = {str(RepArtifact.TIMING), str(RepArtifact.VALIDATION)}
_OUTPUT_NAMES = {str(artifact) for artifact in REP_OUTPUTS}


@pytest.fixture
def config_dir(tmp_path: Path) -> Path:
    cfg = tmp_path / "config"
    cfg.mkdir()
    shutil.copy(REPO_CONFIG / "_default.yaml", cfg / "_default.yaml")
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "simace"\n')
    (cfg / "t.yaml").write_text(yaml.safe_dump({"tiny": TINY}))
    return cfg


@pytest.fixture
def results(tmp_path: Path) -> Layout:
    return Layout(root=tmp_path / "results", logs=tmp_path / "logs")


def _outputs(stages) -> list[str]:
    return [str(out) for stage in stages for out in stage.outputs]


class _Trace:
    """Records the rep-file operations ``_recompute`` makes, in order, as model actions."""

    def __init__(self, monkeypatch, fail_at: str | None = None) -> None:
        self.ops: list[tuple[str, str]] = []
        trace = self
        real_unlink, real_params, real_manifest = Path.unlink, run_mod._write_params, run_mod.write_manifest

        def unlink(path: Path, missing_ok: bool = False) -> None:
            if path.name in _OUTPUT_NAMES - _UNMODELLED:
                trace.ops.append(("unlink", path.name))
            real_unlink(path, missing_ok=missing_ok)

        def params(rep, where) -> None:
            trace.ops.append(("params", ""))
            real_params(rep, where)

        def manifest(path, *args) -> None:
            trace.ops.append(("manifest", ""))
            real_manifest(path, *args)

        monkeypatch.setattr(Path, "unlink", unlink)
        monkeypatch.setattr(run_mod, "_write_params", params)
        monkeypatch.setattr(run_mod, "write_manifest", manifest)

        class Stage(launch_mod.Launcher):
            """A stage that publishes its declared outputs, or exits 1 at ``fail_at``."""

            def run(self, cmd, log_path, extra_env=None):
                name = cmd[cmd.index("simace") + 1]
                trace.ops.append(("stage", name))
                if name == fail_at:
                    return launch_mod.StageResult(0.0, 1.0, None, 1, False)
                stage = next(s for s in STAGES if s.name == name)
                for out in stage.outputs:
                    (trace.rep_dir / str(out)).write_text(f"{name} output\n")
                return launch_mod.StageResult(0.0, 1.0, None, 0, False)

        self.launcher = Stage({})
        self.rep_dir = Path()


def _seed_files(rep: ResolvedRep, where: Layout, stages) -> None:
    rep.dir(where).mkdir(parents=True, exist_ok=True)
    for name in ["params.yaml", "timing.tsv", *_outputs(stages)]:
        (rep.dir(where) / name).write_text("old\n")


def _expected(unlinks: list[str], stages, manifest: bool) -> list[tuple[str, str]]:
    ops = [("unlink", name) for name in unlinks] + [("params", "")]
    ops += [("stage", stage.name) for stage in stages]
    return ops + ([("manifest", "")] if manifest else [])


def test_fresh_build_clears_manifest_first_then_outputs_then_params_then_stages(config_dir, results, monkeypatch):
    """Model: Begin(r, 0) -> Unlink* over UnlinkList(0) -> WriteParams -> Launch per stage -> WriteManifest."""
    rep = _rep(config_dir, 1)
    _seed_files(rep, results, STAGES)
    (rep.dir(results) / "run.yaml").write_text("old\n")
    trace = _Trace(monkeypatch)
    trace.rep_dir = rep.dir(results)
    assert run_mod._recompute(rep, results, trace.launcher, run_mod._Console()) is None
    unlinks = ["run.yaml", "params.yaml", *_outputs(STAGES)]
    assert trace.ops == _expected(unlinks, STAGES, manifest=True)


def test_resume_clears_manifest_then_later_outputs_and_keeps_earlier_ones(config_dir, results, monkeypatch):
    """Model: Begin(r, k) with UnlinkList(k) = run.yaml, then the outputs of stages after k."""
    rep = _rep(config_dir, 1)
    _seed_files(rep, results, STAGES)
    (rep.dir(results) / "run.yaml").write_text("old\n")
    trace = _Trace(monkeypatch)
    trace.rep_dir = rep.dir(results)
    assert run_mod._recompute(rep, results, trace.launcher, run_mod._Console(), first=1) is None
    assert trace.ops == _expected(["run.yaml", *_outputs(STAGES[1:])], STAGES[1:], manifest=True)


def test_until_builds_a_prefix_and_fingerprints_only_it(config_dir, results, monkeypatch):
    """Model: Launch stops past until[r]; WriteManifest's dom is params plus OutsThrough(until)."""
    rep = _rep(config_dir, 1)
    trace = _Trace(monkeypatch)
    trace.rep_dir = rep.dir(results)
    assert run_mod._recompute(rep, results, trace.launcher, run_mod._Console(), until=1) is None
    assert trace.ops == _expected(["run.yaml", "params.yaml", *_outputs(STAGES)], STAGES[:1], manifest=True)
    recorded = status_on_disk(rep, results)
    assert recorded.state is RepState.PARTIAL


def test_a_failed_stage_writes_no_manifest(config_dir, results, monkeypatch):
    """Model: Wait on a failed child -> done, never WriteManifest."""
    rep = _rep(config_dir, 1)
    trace = _Trace(monkeypatch, fail_at=STAGES[1].name)
    trace.rep_dir = rep.dir(results)
    assert run_mod._recompute(rep, results, trace.launcher, run_mod._Console()) is not None
    assert trace.ops == _expected(["run.yaml", "params.yaml", *_outputs(STAGES)], STAGES[:2], manifest=False)
    assert not rep.path(results, RepArtifact.RUN_MANIFEST).exists()


@pytest.mark.parametrize(
    ("state", "force", "until", "expected"),
    [
        (RepState.ABSENT, False, 3, ("compute", 0)),
        (RepState.INCOMPLETE, False, 3, ("compute", 0)),
        (RepState.PARTIAL, False, 3, ("compute", 1)),
        (RepState.COMPLETE, False, 3, ("skip", None)),
        (RepState.STALE, False, 3, ("refuse", None)),
        (RepState.STALE, True, 3, ("compute", 0)),
        (RepState.PARTIAL, True, 3, ("compute", 0)),
        (RepState.COMPLETE, True, 3, ("compute", 0)),
    ],
)
def test_classify_acts_on_each_state_as_the_model_does(monkeypatch, state, force, until, expected):
    """Model: Classify(r)'s IF chain."""
    monkeypatch.setattr(run_mod, "status_on_disk", lambda rep, results, until: RepStatus(state))
    monkeypatch.setattr(run_mod, "built_stages", lambda rep, layout: STAGES[:1])
    run = SimpleNamespace(scenario="s", requested=[SimpleNamespace(rep=1)])
    outcome = run_mod._classify(run, None, run_mod._Console(), force=force, until=until)
    if outcome.to_compute:
        got = ("compute", outcome.to_compute[0][1])
    else:
        got = ("refuse", None) if outcome.refused else ("skip", None)
    assert got == expected


def _bump(value):
    return value + 1 if isinstance(value, int) and not isinstance(value, bool) else value + 0.125


def test_status_compares_only_the_built_stages_keys_and_fingerprints(config_dir, results):
    """Model: Stale(r) compares Pfx(cfg, man.k); Trusted needs every fingerprinted file unchanged."""
    rep = _rep(config_dir, 1)
    _seed_files(rep, results, STAGES[:1])
    write_manifest(
        rep.path(results, RepArtifact.RUN_MANIFEST),
        expected_manifest(rep, STAGES[:1]),
        rep_outputs(rep, results, STAGES[:1]),
    )
    assert status_on_disk(rep, results).state is RepState.PARTIAL

    later = next(
        k for k in sorted(set(STAGES[1].keys) - set(STAGES[0].keys)) if isinstance(rep.params.get(k), (int, float))
    )
    moved_later = ResolvedRep(rep.folder, rep.scenario, rep.rep, {**rep.params, later: _bump(rep.params[later])})
    assert status_on_disk(moved_later, results).state is RepState.PARTIAL

    built = next(k for k in sorted(STAGES[0].keys) if isinstance(rep.params.get(k), (int, float)))
    moved_built = ResolvedRep(rep.folder, rep.scenario, rep.rep, {**rep.params, built: _bump(rep.params[built])})
    assert status_on_disk(moved_built, results).state is RepState.STALE

    output = rep.dir(results) / _outputs(STAGES[:1])[0]
    output.write_text("rewritten with other content\n")
    assert status_on_disk(rep, results).state is RepState.INCOMPLETE
    output.unlink()
    assert status_on_disk(rep, results).state is RepState.INCOMPLETE


def test_stages_are_started_holding_the_scenario_lock(config_dir, tmp_path, monkeypatch):
    """Model: LockHeld counts a running child. `_run_reps` hands the lock fd to the stage launcher;

    ``tests/cli/test_run.py::test_stage_keeps_scenario_locked_if_orchestrator_is_killed`` proves
    the launcher passes it on to the stage process.
    """
    seen: list[tuple[int, ...]] = []
    monkeypatch.setattr(
        run_mod, "_compute", lambda reps, _layout, launcher, *a, **k: seen.append(launcher.lock_fds) or {}
    )
    roots = ["--results", str(tmp_path / "results"), "--logs", str(tmp_path / "logs")]
    assert _run(config_dir, roots, "tiny", "--rep", "1", "--no-plots") == 0
    assert len(seen) == 1
    assert len(seen[0]) == 1
