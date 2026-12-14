from argparse import Namespace
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import Mock

import psutil
import pytest

from ego2skill.pipeline import configure
from ego2skill.tools import budget, deadline


def spawn_detached(path):
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    Path(path).write_text(str(child.pid))
    time.sleep(60)


def test_deadline_stops_detached_model_and_tools(tmp_path):
    path = tmp_path / "pid"
    started = time.monotonic()
    with pytest.raises(budget.Exhausted, match="Reconstruction"):
        deadline.call(spawn_detached, (path,), seconds=0.5, label="Reconstruction")
    assert time.monotonic() - started < 5
    pid = int(path.read_text())
    for _ in range(50):
        if not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
            break
        time.sleep(0.02)
    else:
        pytest.fail("Detached child survived the stage deadline")


def test_stage_can_return_large_data_without_pipe_deadlock():
    result = deadline.call(lambda: {"scene": "x" * 200000}, seconds=2)
    assert len(result["scene"]) == 200000


def test_stage_error_is_not_mistaken_for_success():
    def fail():
        raise ValueError("bad scene")
    with pytest.raises(deadline.StageFailed, match="bad scene"):
        deadline.call(fail, seconds=2)


def test_configured_model_timeout_and_remaining_episode_time(tmp_path):
    path = budget.start(tmp_path, seconds=20)
    agent = Mock()
    session = budget.Session(agent, {"budget_files": [path]}, timeout=7)
    session.ask("test")
    assert agent.ask.call_args.kwargs["timeout"] == 7
    session = budget.Session(agent, {"budget_files": [path]}, timeout=14400)
    session.ask("test")
    assert 0 < agent.ask.call_args.kwargs["timeout"] <= 20


def test_expired_time_is_not_reported_as_exhausted_calls(tmp_path):
    import json
    path = Path(budget.start(tmp_path))
    data = json.loads(path.read_text())
    data["deadline"] = time.time() - 1
    path.write_text(json.dumps(data))
    with pytest.raises(budget.Exhausted, match="Time budget"):
        budget.charge({"budget_files": [str(path)]}, "calls")


def test_external_limits_and_cli_override():
    options = Namespace(reuse_assets=None, episode_seconds=12)
    result = configure(options, {"pipeline": {"reconstruction_seconds": 5400,
        "execution_seconds": 9000, "episode_seconds": 1800, "continue_unfinished": True}})
    assert options.reconstruction_seconds == 5400
    assert options.max_seconds == 9000
    assert options.episode_seconds == 12
    assert result["continue_unfinished"] is True


@pytest.mark.parametrize("value", [-1, True, "5400", float("nan")])
def test_invalid_external_limits_are_rejected(value):
    with pytest.raises(ValueError, match="reconstruction_seconds"):
        configure(Namespace(reuse_assets=None), {"pipeline": {"reconstruction_seconds": value}})
