import json

import mujoco
import numpy as np
import pytest

from ego2skill.execution import checkpoint
from ego2skill.tools import contracts, state
from ego2skill.tools.io import read, write


@pytest.fixture
def scene(tmp_path, monkeypatch):
    model = mujoco.MjModel.from_xml_string('''<mujoco><option timestep=".01" gravity="0 0 0"/>
    <worldbody><body name="box"><joint name="slide" type="slide" axis="1 0 0"/>
    <geom type="box" size=".05 .05 .05" mass="1"/></body></worldbody>
    <actuator><motor joint="slide"/></actuator></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    initial = tmp_path / "initial.npz"
    np.savez(initial, **state.snapshot(model, data))
    context = {"initial_state": str(initial), "budget_files": []}
    root = tmp_path / "episode"
    write(root / "execution/hawor_draft.json", {"goals": [], "hands": {}})
    monkeypatch.setattr(checkpoint, "contract", lambda context, program, draft: program)

    def candidate(name, force=1):
        output = root / "execution" / name
        output.mkdir(parents=True)
        model = mujoco.MjModel.from_xml_string('''<mujoco><option timestep=".01" gravity="0 0 0"/>
        <worldbody><body name="box"><joint name="slide" type="slide" axis="1 0 0"/>
        <geom type="box" size=".05 .05 .05" mass="1"/></body></worldbody>
        <actuator><motor joint="slide"/></actuator></mujoco>''')
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        mujoco.mj_saveModel(model, str(output / "scene.mjb"), None)
        states, controls, poses, quats = [state.snapshot(model, data)["integration_state"]], [], [], []
        for _ in range(8):
            data.ctrl[:] = force
            controls.append(data.ctrl.copy())
            poses.append(data.mocap_pos.copy()); quats.append(data.mocap_quat.copy())
            mujoco.mj_step(model, data); mujoco.mj_forward(model, data)
            states.append(state.snapshot(model, data)["integration_state"])
        np.savez(output / "trajectory.npz", state=states, state_spec=int(mujoco.mjtState.mjSTATE_INTEGRATION),
                 ctrl=controls, mocap_pos=poses, mocap_quat=quats,
                 source_time=np.arange(len(states)) * model.opt.timestep)
        np.savez(output / "final_state.npz", **state.snapshot(model, data))
        write(output / "program.json", {"goals": [], "hands": {}})
        for name in ("simulation.mp4", "comparison.mp4"):
            (output / name).write_bytes(b"fixture video")
        report = dict(simulation_complete=True, prefix_only=False, physics_valid=True, warnings=0,
            max_penetration_m=.001, state_key=contracts.state_key(context), task_success=False,
            output=str(output), final_state=str(output / "final_state.npz"), replay={"passed": True}, fps=30)
        write(output / "result.json", report)
        return output, float(data.qpos[0])
    return root, context, candidate


def test_selects_goal_progress_and_hands_over_exact_real_state(scene):
    root, context, candidate = scene
    best, position = candidate("early_good", force=1)
    candidate("late_worse", force=.1)
    goals = [{"body": "box", "pose": [position, 0, 0, 1, 0, 0, 0],
              "position_tolerance_m": 1e-6, "rotation_tolerance_rad": .01}]
    result, following = checkpoint.select(context, {"goals": goals}, root)
    assert result["output"] == str(best)
    assert result["task_success"] is False
    assert result["continued_unfinished"] is True
    assert following["initial_state"] == str(best / "final_state.npz")
    assert following["state_key"] == contracts.state_key(following)
    assert following["continuation"] is True
    assert read(root / "handoff.json")["goal_checks"][0]["passed"]


@pytest.mark.parametrize("changes", [
    {"prefix_only": True}, {"simulation_complete": False}, {"physics_valid": False},
    {"warnings": 1}, {"max_penetration_m": .006}, {"state_key": "another episode"},
    {"replay": {"passed": False}},
])
def test_rejects_unusable_results(scene, changes):
    root, context, candidate = scene
    output, _ = candidate("bad")
    result = read(output / "result.json"); result.update(changes)
    write(output / "result.json", result)
    assert checkpoint.select(context, {"goals": []}, root) is None


def test_rejects_fabricated_final_state(scene):
    root, context, candidate = scene
    output, _ = candidate("bad")
    with np.load(output / "final_state.npz") as saved:
        values = {key: saved[key] for key in saved.files}
    values["qpos"] = values["qpos"] + 1
    np.savez(output / "final_state.npz", **values)
    assert checkpoint.select(context, {"goals": []}, root) is None
    assert "Final state is not the executed state" in json.dumps(read(root / "handoff.json"))


def test_rechecks_replay_instead_of_trusting_report(scene):
    root, context, candidate = scene
    output, _ = candidate("bad")
    with np.load(output / "trajectory.npz") as archive:
        values = {key: archive[key] for key in archive.files}
    values["state"][3, 1] += 1
    np.savez(output / "trajectory.npz", **values)
    assert checkpoint.select(context, {"goals": []}, root) is None


def test_does_not_retain_claimed_task_pass_when_actual_goals_fail(scene):
    root, context, candidate = scene
    output, _ = candidate("claimed_pass")
    result = read(output / "result.json"); result["task_success"] = True
    write(output / "result.json", result)
    goals = [{"body": "box", "pose": [2, 0, 0, 1, 0, 0, 0],
              "position_tolerance_m": .001, "rotation_tolerance_rad": .01}]
    selected, _ = checkpoint.select(context, {"goals": goals}, root)
    assert selected["task_success"] is False
    assert selected["continued_unfinished"] is True
