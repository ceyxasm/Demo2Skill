from argparse import Namespace
from pathlib import Path

import pytest

from ego2skill import pipeline
from ego2skill.execution import checkpoint
from ego2skill.orchestration import stage as orchestration
from ego2skill.tools import budget
from ego2skill.tools.io import read, write


@pytest.fixture
def pipeline_run(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    write(config, {"codex": {}, "reconstruction": {}, "pipeline": {"continue_unfinished": True}})
    initial, next_state, final = [tmp_path / name for name in ("initial.npz", "next.npz", "final.npz")]
    for index, path in enumerate((initial, next_state, final)):
        path.write_bytes(str(index).encode())
    options = Namespace(output=str(tmp_path / "run"), video=str(tmp_path / "input.mp4"), llm_config=str(config),
        reuse_reconstruction=None, reuse_assets=None, initial_state=None, reconstruct_only=False, hand_collision=None)
    context = dict(video=options.video, scene="scene.xml", initial_state=str(initial), run=options.output,
        fps=30, width=640, height=480, camera="ego", continuation=False)
    monkeypatch.setattr(pipeline, "_reconstruct", lambda *args: ({}, context.copy()))
    monkeypatch.setattr(orchestration, "run", lambda *args: [{"interval": [0, 1]}, {"interval": [1, 2]}])
    seen = []

    def episode(current, plan, directory, config, trials):
        seen.append(current.copy())
        if len(seen) == 1:
            # A real deadline has already stopped the worker; this checks the
            # pipeline's control path after that stop, without model/GPU calls.
            raise budget.Exhausted("Episode time budget exhausted")
        return dict(task_success=True, physics_valid=True, simulation_complete=True)

    monkeypatch.setattr(pipeline, "_episode", episode)
    def select(current, plan, directory):
        result = dict(task_success=False, physics_valid=True, simulation_complete=True,
            continued_unfinished=True, episode_status="unfinished", output=str(directory / "execution/best"),
            final_state=str(next_state))
        following = dict(current, initial_state=str(next_state), state_key="actual-final-state", continuation=True,
                         previous_execution=result["output"])
        return result, following
    monkeypatch.setattr(checkpoint, "select", select)
    monkeypatch.setattr(pipeline, "handoff", lambda current, result: dict(current, initial_state=str(final)))
    return options, seen, next_state, final


def test_next_episode_uses_previous_actual_state_and_keeps_failure(pipeline_run):
    options, seen, next_state, final = pipeline_run
    result = pipeline.run(options)
    assert len(seen) == 2
    assert seen[1]["initial_state"] == str(next_state)
    assert seen[1]["continuation"] is True
    # A fresh episode gets its own deadline, not the previous expired budget.
    assert seen[0]["budget_files"][-1] != seen[1]["budget_files"][-1]
    assert result["stage"] == "incomplete"
    assert result["task_success"] is False
    assert result["continued_unfinished_episodes"] == [0]
    assert result["episodes"][0]["episode_status"] == "unfinished"
    assert result["final_state"] == str(final)


def test_stops_when_no_usable_checkpoint_exists(pipeline_run, monkeypatch):
    options, seen, _, _ = pipeline_run
    monkeypatch.setattr(checkpoint, "select", lambda *args: None)
    result = pipeline.run(options)
    assert len(seen) == 1
    assert result["stage"] == "incomplete"
    assert result["episodes"][0]["handoff_failure"] == "No usable full-episode checkpoint"


def test_default_policy_does_not_skip_failed_episode(pipeline_run):
    options, seen, _, _ = pipeline_run
    options.continue_unfinished = False
    result = pipeline.run(options)
    assert len(seen) == 1
    assert result["continued_unfinished_episodes"] == []


def test_expired_shared_budget_never_starts_next_episode(pipeline_run, monkeypatch):
    options, seen, _, _ = pipeline_run
    def expire(context, episode, directory, config, trials):
        seen.append(context)
        path = Path(context["budget_files"][0])
        value = read(path); value["deadline"] = 1
        write(path, value)
        raise budget.Exhausted("Shared execution deadline")
    monkeypatch.setattr(pipeline, "_episode", expire)
    result = pipeline.run(options)
    assert len(seen) == 1
    assert result["stage"] == "incomplete"
    assert "Time budget exhausted" in result["stop_reason"]


def test_reconstruction_total_deadline_stops_before_execution(pipeline_run, monkeypatch):
    import time
    options, seen, _, _ = pipeline_run
    options.reconstruction_seconds = .1
    monkeypatch.setattr(pipeline, "_reconstruct", lambda *args: time.sleep(30))
    result = pipeline.run(options)
    assert result["stage"] == "incomplete"
    assert "Reconstruction time budget" in result["stop_reason"]
    assert not seen
