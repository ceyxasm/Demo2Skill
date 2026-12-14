"""Choose a real, full-episode execution when formal task acceptance is unfinished."""
from pathlib import Path

from ego2skill.tools import acceptance, budget, contracts, physics
from ego2skill.tools.io import read, write
from .program import contract


def select(context, plan, root):
    """Prefer achieved goals, then lower penetration; never manufacture a pass.

    Only completed, exported executions are candidates. Prefix trials, other
    episodes' states and non-replayable results cannot be handed to the next
    episode. Replay and handoff verify the saved controls and exact final state;
    they do not call a model or create a new motion attempt.
    """
    root = Path(root)
    work = (root / "execution").resolve()
    if not (work / "hawor_draft.json").is_file():
        write(root / "handoff.json", dict(selected_execution=None, reason="No completed alignment draft"))
        return None
    draft = read(work / "hawor_draft.json")
    candidates, rejected = [], []
    for report_path in sorted(work.rglob("result.json")):
        output = report_path.parent.resolve()
        if not output.is_relative_to(work):
            continue
        try:
            budget.remaining(context)
            result = read(report_path)
            if not result.get("simulation_complete") or result.get("prefix_only"):
                continue
            if result.get("physics_valid") is not True or result.get("warnings") != 0:
                continue
            if not 0 <= float(result["max_penetration_m"]) <= 0.005:
                continue
            if result.get("state_key") != contracts.state_key(context):
                continue
            if result.get("replay", {}).get("passed") is not True:
                continue
            if not all((output / name).is_file() for name in (
                "scene.mjb", "trajectory.npz", "final_state.npz", "program.json",
                "simulation.mp4", "comparison.mp4",
            )):
                continue
            contract(context, read(output / "program.json"), draft)
            # Compare actual final geometry against the original plan's goals,
            # rather than trusting a model-written score or its latest attempt.
            goals = acceptance.goal_checks(output, plan.get("goals", []))
            passed = sum(check["passed"] is True for check in goals)
            if goals and passed != len(goals) and result.get("task_success") is True:
                result = dict(result, task_success=False)
            rank = (result.get("task_success") is True, passed, -result["max_penetration_m"])
            candidates.append((rank, output, result, goals))
        except (ValueError, TypeError, KeyError, OSError, IndexError, ArithmeticError, RuntimeError) as exc:
            if isinstance(exc, budget.Exhausted):
                raise
            rejected.append(dict(output=str(output), reason=str(exc)))

    for _, output, result, goals in sorted(candidates, key=lambda item: item[0], reverse=True):
        try:
            budget.remaining(context)
            replay = physics.replay(output, context=context)
            if replay.get("passed") is not True:
                raise ValueError("Saved execution failed exact replay")
            selected = dict(result, output=str(output), final_state=str(output / "final_state.npz"),
                            simulation=str(output / "simulation.mp4"), comparison=str(output / "comparison.mp4"),
                            replay=replay)
            # This checks that final_state.npz is precisely the last integration
            # state of this trajectory. No object or hand reset is permitted.
            following = contracts.handoff(context, selected)
            unfinished = selected.get("task_success") is not True
            selected.update(task_success=not unfinished, continued_unfinished=unfinished,
                            episode_status="unfinished" if unfinished else "passed")
            receipt = dict(selected_execution=str(output), continued_unfinished=unfinished,
                           goal_checks=goals, rejected=rejected,
                           remaining_issues=selected.get("visual_review", {}).get("remaining_issues", []),
                           final_state=selected["final_state"])
            selected["handoff_report"] = write(root / "handoff.json", receipt)
            return selected, following
        except (ValueError, TypeError, KeyError, OSError, IndexError, ArithmeticError, RuntimeError) as exc:
            if isinstance(exc, budget.Exhausted):
                raise
            rejected.append(dict(output=str(output), reason=str(exc)))
    write(root / "handoff.json", dict(selected_execution=None, rejected=rejected,
                                     reason="No complete, physics-valid, replayable exported checkpoint"))
    return None
