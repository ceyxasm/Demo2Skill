"""Input: video/config. Output: task episodes with world-space HaWoR drafts, unified physical refinement, and exact export."""
import argparse
import math
import os
from pathlib import Path
import traceback
from ego2skill.tools.io import read, write
from ego2skill.tools.contracts import state_key, handoff


def configure(options, config):
    """CLI overrides the external JSON; absent limits retain upstream defaults."""
    settings = config.get("pipeline", {})
    if not isinstance(settings, dict):
        raise ValueError("pipeline configuration must be an object")
    names = {"reconstruction_seconds": "reconstruction_seconds", "max_seconds": "execution_seconds",
             "episode_seconds": "episode_seconds", "model_timeout": "model_timeout",
             "max_trials": "max_trials", "max_model_calls": "max_model_calls",
             "episode_model_calls": "episode_model_calls", "max_total_trials": "max_total_trials"}
    effective = {}
    for argument, key in names.items():
        value = getattr(options, argument, None)
        value = settings.get(key, 0) if value is None else value
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be a finite nonnegative number (0 = unlimited)")
        if argument in ("max_trials", "max_model_calls", "episode_model_calls", "max_total_trials") and value != int(value):
            raise ValueError(f"{key} must be a whole number")
        setattr(options, argument, value)
        effective[key] = value
    continuation = getattr(options, "continue_unfinished", None)
    continuation = settings.get("continue_unfinished", False) if continuation is None else continuation
    if not isinstance(continuation, bool):
        raise ValueError("continue_unfinished must be a boolean")
    options.continue_unfinished = continuation
    effective["continue_unfinished"] = continuation
    for key, choices, default in (("hand_collision", ("mesh", "capsule"), "mesh"),
                                  ("hand_tracker", ("hawor",), "hawor")):
        value = getattr(options, key, None) or settings.get(key, default)
        if value not in choices:
            raise ValueError(f"Unsupported {key}: {value}")
        # Keep None for reused assets unless the operator explicitly requested a
        # collision rebuild (the reconstruction stage already enforces this).
        if key != "hand_collision" or not options.reuse_assets or getattr(options, key, None) or key in settings:
            setattr(options, key, value)
        effective[key] = value
    return effective


def _reconstruct(context, options, root):
    """The total reconstruction deadline includes grounding, assembly and camera setup."""
    from ego2skill.reconstruction.stage import run as reconstruct
    from ego2skill.reconstruction.hand_support import supports
    from ego2skill.tools.camera import prepare
    reconstructed = reconstruct(context)
    assets = reconstructed["assets"]; info = assets["source_video"]
    current = dict(video=context.video, scene=assets["scene"], initial_state=assets["initial_state"],
                   run=str(root), fps=info["fps"], duration=(info["frame_count"] - 1) / info["fps"],
                   width=info["width"], height=info["height"], camera="ego", continuation=False)
    current["initial_hand_support"] = supports(reconstructed["model"])
    current["model_timeout"] = options.model_timeout
    current["hand_tracker"] = options.hand_tracker
    current["state_key"] = state_key(current)
    current.update(prepare(current, root / "reconstruction", root / "calibration"))
    return assets, current


def _episode(context, episode, directory, config, max_trials):
    from ego2skill.execution import alignment, stage as execution
    draft = alignment.run(context, episode, directory, config)
    from ego2skill.tools.io import dump
    dump(Path(context["run"]) / "status.json", dict(stage="joint_trial", episode=int(directory.name), pid=os.getpid()))
    return execution.run(context, episode, draft, directory, config, max_trials)


def _bounded(function, args, context, label):
    from ego2skill.tools import budget, deadline
    seconds = budget.remaining(context)
    return deadline.call(function, args, seconds=0 if seconds == budget.UNLIMITED_TIMEOUT else seconds, label=label)


def run(options):
    from ego2skill.common.video import VideoOptions, VideoRun
    from ego2skill.orchestration import stage as orchestration
    from ego2skill.tools import budget, deadline
    from ego2skill.execution import checkpoint
    config = read(options.llm_config)
    effective = configure(options, config)
    root = Path(options.output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / "tmp").mkdir()
    os.environ["TMPDIR"] = str(root / "tmp")
    max_trials = getattr(options, "max_trials", 0)
    context = VideoRun(VideoOptions(
        video=options.video, output=str(root), llm_config=options.llm_config, gpu_lock="",
        reuse_reconstruction=options.reuse_reconstruction, reuse_assets=options.reuse_assets,
        initial_state=options.initial_state, max_trials=max_trials,
        hand_collision=getattr(options, "hand_collision", None)))
    config["pipeline"] = effective
    write(root / "llm.json", config)
    write(root / "effective_options.json", effective)
    results, continued = [], []
    try:
        assets, current = deadline.call(_reconstruct, (context, options, root),
                                        seconds=options.reconstruction_seconds, label="Reconstruction")
        if options.reconstruct_only:
            context.status("reconstructed", assets=assets)
            return write(root / "result.json", dict(stage="reconstructed", assets=assets))
        current["budget_files"] = [budget.start(
            root,
            getattr(options, "max_model_calls", 0),
            getattr(options, "max_total_trials", 0),
            getattr(options, "max_seconds", 0),
        )]
        current["continue_unfinished"] = options.continue_unfinished
        context.status("orchestration_and_tracking")
        episodes = _bounded(orchestration.run, (current, root, config), current, "Execution planning/tracking")
        for i, episode in enumerate(episodes):
            directory = root / "episodes" / f"{i:03d}"
            episode_context = dict(
                current,
                episode_interval=episode["interval"],
                budget_files=current["budget_files"] + [budget.start(
                    directory,
                    getattr(options, "episode_model_calls", 0),
                    max_trials,
                    getattr(options, "episode_seconds", 0),
                )],
            )
            context.status("hawor_draft", episode=i)
            try:
                result = _bounded(_episode, (episode_context, episode, directory, config, max_trials),
                                  episode_context, f"Episode {i + 1}")
            except (budget.Exhausted, deadline.StageFailed) as exc:
                result = dict(task_success=False, simulation_complete=False, stop_reason=str(exc))
            if result.get("task_success") is True:
                current = _bounded(handoff, (current, result), current, "Execution handoff")
                result.update(episode_status="passed", continued_unfinished=False)
            elif options.continue_unfinished:
                # The expired episode budget must not leak into the next one.
                # Replay/selection is bounded by the shared execution deadline.
                validation_context = dict(episode_context, budget_files=current["budget_files"])
                selected = _bounded(checkpoint.select, (validation_context, episode, directory),
                                    current, "Checkpoint selection")
                if selected is None:
                    result["handoff_failure"] = "No usable full-episode checkpoint"
                    results.append(result)
                    break
                chosen, following = selected
                chosen["stop_reason"] = result.get("stop_reason", "Episode unfinished")
                result = chosen
                current.update({key: following[key] for key in
                                ("initial_state", "state_key", "continuation", "previous_execution")})
                if result["continued_unfinished"]:
                    continued.append(i)
                    context.status("episode_handoff", episode=i, unfinished=True,
                                   selected_execution=result["output"], final_state=result["final_state"])
            else:
                results.append(result)
                break
            results.append(result)
            write(directory / "result.json", result)
        outcomes = [r["task_success"] for r in results]
        result = dict(
            stage="finished" if results and len(results) == len(episodes) and all(outcomes) else "incomplete",
            episodes=results, final_state=current["initial_state"],
            planned_episode_count=len(episodes), continued_unfinished_episodes=continued,
            task_success=False if False in outcomes else (True if all(x is True for x in outcomes) else None),
            physics_valid=all(r.get("physics_valid", False) for r in results) if results else False,
            stop_reason=next((r.get("stop_reason", "failed") for r in results if not r["task_success"]), "passed"),
        )
        write(root / "result.json", result); context.status(result["stage"], result=result)
        return result
    except budget.Exhausted as exc:
        result = dict(stage="incomplete", task_success=False, episodes=results,
                      continued_unfinished_episodes=continued, stop_reason=str(exc))
        write(root / "result.json", result); context.status("incomplete", result=result)
        return result
    except BaseException as exc:
        (root / "error.txt").write_text(traceback.format_exc())
        context.status("failed", error=str(exc))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video")
    parser.add_argument("--output", required=True, help="New run directory; existing paths are rejected")
    parser.add_argument("--llm-config", required=True)
    parser.add_argument("--reuse-reconstruction")
    parser.add_argument("--reuse-assets")
    parser.add_argument("--initial-state")
    parser.add_argument("--reconstruct-only", action="store_true")
    parser.add_argument("--hand-collision", choices=("mesh", "capsule"))
    parser.add_argument("--hand-tracker", choices=("hawor",))
    parser.add_argument("--reconstruction-seconds", type=int, help="Whole reconstruction stage; 0 = unlimited")
    parser.add_argument("--continue-unfinished", action=argparse.BooleanOptionalAction, default=None,
                        help="Hand over a verified checkpoint without claiming task acceptance")
    parser.add_argument("--max-trials", type=int, help="Physics trial limit per episode; 0 = unlimited")
    parser.add_argument("--max-model-calls", type=int, help="0 = unlimited")
    parser.add_argument("--episode-model-calls", type=int, help="0 = unlimited")
    parser.add_argument("--max-total-trials", type=int, help="0 = unlimited")
    parser.add_argument("--max-seconds", type=int, help="Whole planning/tracking/execution stage; 0 = unlimited")
    parser.add_argument("--model-timeout", type=int, help="0 = unlimited")
    parser.add_argument("--episode-seconds", type=int, help="Alignment/refinement per episode; 0 = unlimited")
    options = parser.parse_args()
    for name in ("reconstruction_seconds", "max_trials", "max_model_calls", "episode_model_calls", "max_total_trials", "max_seconds", "model_timeout", "episode_seconds"):
        if getattr(options, name) is not None and getattr(options, name) < 0:
            parser.error(f"--{name.replace(chr(95), chr(45))} cannot be negative")
    run(options)


if __name__ == "__main__":
    main()
