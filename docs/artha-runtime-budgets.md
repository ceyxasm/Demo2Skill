# Configurable budgets and unfinished episode handover

This branch changes Demo2Skill's normal pipeline, not a separate experiment runner.
This branch is under review and has not been deployed. The existing product
adapter continues to publish the native scene, episode outputs and actual status.

## Configuration outside the image

The product reads a mounted `runtime.json`. Its `llm` block becomes the fork's
configuration file, and its `pipeline` block is included alongside it. For example:

```json
{
  "pipeline": {
    "reconstruction_seconds": 5400,
    "execution_seconds": 9000,
    "episode_seconds": 1800,
    "continue_unfinished": true,
    "hand_collision": "mesh",
    "hand_tracker": "hawor"
  }
}
```

The per-round setting remains `reconstruction.timeout_seconds=2700` inside the
fork's LLM configuration, with `reconstruction.rounds=2`. Reconstruction and
execution can have different model IDs and reasoning effort. The adapter no
longer replaces those operator values with constants.

The fork also accepts `--reconstruction-seconds`, `--max-seconds` (execution total),
`--episode-seconds`, and `--continue-unfinished` / `--no-continue-unfinished`.
CLI options take precedence over JSON. Absent budgets remain unlimited and
continuation remains disabled, preserving the original upstream defaults.
Call/trial-count flags are unchanged; the product template adds no count caps.

Each job snapshots the LLM config and effective options. Edits to the shared
runtime config affect future jobs only. Settings changes require no image rebuild
after the initial implementation image is deployed.

## Time boundaries

```text
Reconstruction — maximum 90 minutes
  Video/grounding preparation
  Authoring round 1 — maximum 45 minutes
  Authoring round 2 — maximum 45 minutes
  Hand-scale grounding, robot assembly and camera setup

Execution — one shared 150-minute budget
  Episode planning and HaWoR tracking
  For each planned episode:
    Alignment and refinement — maximum 30 minutes
    Checkpoint validation/handover — within remaining shared budget
```

Reconstruction preparation consumes the same 90-minute budget, so both authoring
rounds cannot each use their full 45 minutes after lengthy preparation. Limits
are ceilings, not reserved time. There is no five-episode limit.

Timed stages run in supervised child processes. At the deadline the supervisor
stops the worker and its descendants, including Codex processes that started
separate process groups. This bounds long native tools as well as model calls.
Model-call timeouts also use the minimum of the configured per-call timeout and
the remaining episode/shared budget. Reconstruction retains upstream's own
per-round Codex watchdog.

Product input download, final artifact upload and adapter-side USD export are
outside these upstream stage budgets. A four-hour sum therefore does not imply a
four-hour wall-clock deadline for every byte of product input/output processing.

## Handover

```text
Attempt an episode
  Formal task acceptance passed -> use its exact executed final state
  Otherwise, when continuation is enabled:
    Find full-episode exported checkpoints from this episode's workspace
    Reject incomplete/prefix trials and wrong initial-state identities
    Require clean physics, <=5 mm penetration, zero warnings and prior replay pass
    Validate commands against frozen goals/intent and continuation conditions
    Rank by formal acceptance, actual numeric goals achieved, then penetration
    Recheck native replay and exact saved final integration state
    Select the first usable checkpoint
      Record it as unfinished unless it genuinely passed
      Begin the next episode from its actual final state
    No usable checkpoint -> stop
  Shared execution deadline exhausted -> stop
```

The selector does not create a golden state, teleport objects, relax goal
tolerances or relabel unverified tasks as passed. All numeric goal measurements
use the original plan. Without measurable numeric goals, ranking cannot promise
semantic task progress: formal acceptance and physical usability remain separate.
Failed replay or corrupted final-state files reject a checkpoint.

If any episode remains unfinished, the overall run stays incomplete even when
all planned episodes have outputs. Existing product success checks are retained.
Per-episode handover receipts and the selected execution path explain what was
carried forward. Raw logs/checkpoints remain available through the product adapter.
The backend also indexes `manifest.json` for failed Demo2Skill jobs, so these
partial episodes appear through the normal episode endpoints without a manual
migration or a fabricated successful job status. No frontend change is required.

## Prompt change

The execution agent is asked to establish an early full, replayable, exported
checkpoint before polishing. It must explain physically necessary HaWoR
deviations rather than undoing an achieved task solely to minimize wrist-distance
error. Frozen task criteria and physics checks remain binding. In continuation
mode, a formal pass ends refinement even if the reviewer lists non-blocking polish.

## Review and deployment

1. Review this fork's local diff and the ML adapter diff.
2. Run deterministic deadline, native replay, checkpoint and pipeline-control tests.
3. After approval, commit/push the fork and pin that exact commit in the image build.
4. Build only Demo2Skill; reuse the existing prepared runtime and weights.
5. Update the mounted runtime JSON, then submit a normal frontend job.

The local review changes are in three repositories: this fork, the ML adapter,
and the backend's partial-episode metadata finalizer. The companion ML/backend
changes remain local and are not included in this fork PR. No VM configuration,
active job, or Docker image has been changed by this implementation.

There is no durable resume-after-crash feature in this change. It automates moving
to the next episode within one run, using the checkpoints already saved. A later
job restart/resume protocol is a separate feature.
