# Sieve

[![codecov](https://codecov.io/gh/WrenchRobotics/wrench-sieve/graph/badge.svg?branch=main)](https://codecov.io/gh/WrenchRobotics/wrench-sieve)

Health checks for robot manipulation datasets, by [Wrench Robotics](https://wrenchrobotics.com).

Sieve finds corrupted, misaligned and broken episodes in a dataset before it reaches the Hugging Face Hub. It reads **LeRobotDataset v3.0** and raw **MCAP** recordings. `sieve check` writes a report; `sieve push` runs the same checks and uploads only what passes.

```
$ sieve check demo/broken --urdf demo/robot.urdf
Sieve 0.1.0.dev0  ·  LeRobotDataset v3.0  ·  20 episodes  ·  9 checks

  ✓ 14 passed    ✗ 6 with errors    ! 0 with warnings only

  timestamps  (1 error)
    ✗     ep 9  Gap of 533 ms in data rows at 1.97 s (expected about 33 ms).
  invalid_values  (1 error)
    ✗     ep 7  NaN in observation.state (dims [3]) for 10 frames from 2.00 s.
  frozen_stream  (1 error)
    ✗     ep 4  observation.images.head stopped changing for 2.97 s while the commanded action kept changing.
  video_alignment  (1 error)
    ✗    ep 12  observation.images.head has 155 frames for 185 data rows (30 frames short).
  joint_limits  (2 errors)
    ✗    ep 15  left_joint4 in action reaches 3.2, past its upper limit 2.6, for 15 frames from 2.00 s.
    ✗    ep 18  right_gripper in action reaches 4, past its upper limit 1, for 1 frame from 1.50 s.
  action_spikes  (1 error)
    ✗    ep 18  right_gripper in action jumps 4 away from its neighbours for 1 frame at 1.50 s (threshold 0.5).
```

## Install

```
pip install -e ".[push,dev]"
```

The `push` extra adds `huggingface_hub`, which `sieve push` needs.

For containerized development, open the repository in VS Code and select
**Dev Containers: Reopen in Container**. The container installs the development
dependencies and Claude Code extension automatically. Open Claude Code in VS Code
and sign in to use it.

## Usage

### `sieve check`

```
sieve check PATH [--format auto|lerobot|mcap] [--config sieve.toml]
                 [--urdf robot.urdf] [--report-dir DIR] [--fail-on error|warning] [--jobs N]
                 [--replay-url TEMPLATE]
```

`PATH` is a LeRobot v3.0 dataset folder, a folder of `.mcap` files (one per episode), or one `.mcap` file. Sieve writes two reports to `<PATH>/.sieve/` unless `--report-dir` is given:

- `report.html`: one self-contained page with a summary, a per-check tally and every episode with its findings. Open it in a browser or attach it to a ticket.
- `report.json`: one entry per finding (check, severity, episode, time range, message) for other tools, including `sieve push`.

Exit codes: `0` passed, `1` findings at or above `--fail-on`, `2` Sieve could not run.

**Links to Replay.** Set a URL template, and each finding in `report.html` links to that moment in Replay. The flagged episode's number links to its first finding:

```toml
[report]
replay_url = "https://replay.example.com/?dataset={dataset}&episode={episode}&t={t}"
replay_dataset = "pick-cube"   # fills {dataset}; defaults to the dataset folder name
```

Placeholders: `{dataset}`, `{episode}`, `{t}` (start, seconds), `{t_end}`, `{check}`, `{stream}`. Values are URL-encoded. `--replay-url` overrides the config for one run.

### `sieve push`

```
sieve push PATH --repo ORG/NAME [--policy block|exclude|warn]
                [--revision BRANCH] [--private] [--config sieve.toml]
                [--urdf robot.urdf] [--fail-on error|warning] [--report-dir DIR] [--dry-run]
```

`sieve push` checks the dataset, applies a policy, and only then uploads it to a Hugging Face dataset repo.

| Policy | When findings meet `--fail-on` (default: errors) |
| --- | --- |
| `block` (default) | Prints the findings and uploads nothing. |
| `exclude` | Uploads a re-indexed copy without the flagged episodes. Dataset-level findings still block. |
| `warn` | Uploads everything, with the report attached. |

Every upload also includes `sieve_report.json` and a **Dataset health** section in the dataset card (`README.md`): episodes checked, passed and excluded, the policy and the checks run. If the dataset or the Hub repo already has a card, Sieve keeps its text and adds or replaces only that section.

How it works:

- **Login.** It uses your own Hugging Face login (`hf auth login` or `HF_TOKEN`). Sieve never stores the token.
- **Report reuse.** If `.sieve/report.json` was written for the same files, settings and Sieve version, push reuses it instead of checking again.
- **What `exclude` rewrites.** The upload is staged in `.sieve/upload/`. Files Sieve doesn't change are linked to the originals, not copied. For LeRobot it rewrites the data and episode-metadata parquet files (episodes renumbered from 0, `index` kept contiguous), `info.json`, and `stats.json` (recomputed from the kept episodes). It then re-runs the schema check on the copy before uploading. `sieve_report.json` maps old episode numbers to new ones.
- **Video in `exclude`.** MP4 files hold many episodes, and cutting them means re-encoding, so they are uploaded unchanged. Frames of excluded episodes stay in the files, but no episode points to them.
- **MCAP.** For MCAP, `exclude` simply leaves out the flagged `.mcap` files.
- **What a LeRobot upload replaces.** It replaces `data/`, `meta/` and `videos/` in the repo, so files left over from an earlier push can't corrupt the dataset. It also moves the `v3.0` tag to the new commit, because LeRobot loads the revision with that tag.
- **Dry runs.** `--dry-run` checks and stages the upload but sends nothing.

Exit codes: `0` uploaded (or dry run), `1` blocked by findings, `2` Sieve could not run (bad arguments, not logged in, Hub error).

From Python, for example at the end of a recording script:

```python
from wrench_sieve import push

result = push("./dataset", "my-org/pick-cube", policy="exclude")
if not result.uploaded:
    print(result.blocked_reason)
```

## Checks

| Check | Catches | Default |
| --- | --- | --- |
| `schema` | info.json totals that disagree with the data; missing files or columns; wrong feature widths; versions other than v3.0 | error |
| `timestamps` | timestamps that repeat, go backwards, or skip more than 1.5 frame periods | error |
| `invalid_values` | NaN or infinite values in state, action or other numeric features | error |
| `frozen_stream` | a camera or state stream that stops changing while the commanded action keeps moving | error |
| `video_alignment` | video frame counts that don't match the data rows; videos that fail to decode | error |
| `short_episode` | episodes shorter than a minimum length | warning |
| `joint_limits` | state or action past a joint's limits, from the URDF or `sieve.toml` | error |
| `action_spikes` | commanded actions that jump away for a frame or two and come back, typical of teleop glitches; optionally, any step over `max_step` | error |
| `embodiment_drift` | episodes whose streams, number of joints, joint names or frame rate differ from the other episodes | error |

The robot checks (the last three) are errors, so by default they block `sieve push`. Their thresholds are still being tuned on real data; if one is too strict for a dataset, tune it below or lower it with `[checks] severity = { action_spikes = "warning" }`.

**Joint limits need a URDF** (`--urdf`, or `[robot] urdf` in `sieve.toml`) or limits in `sieve.toml`. Without either, the check is listed as skipped in the report and the dataset card. Limits are matched to the dataset by joint name: LeRobot's `names` in `info.json`, or the `name` field of MCAP messages. Names are compared case-insensitively, ignoring a `.pos` or `_position` suffix, so `shoulder_pan.pos` matches the URDF joint `shoulder_pan`. If no name matches, the check is skipped and the report lists both sets of names. Unnamed dimensions are called `dim 0`, `dim 1` and so on, and you can set limits for them in `sieve.toml` under those names.

Planned next: self-collision.

## Configuration

Put a `sieve.toml` inside the dataset folder, or pass `--config`. Every setting has a default.

```toml
[checks]
disabled = ["short_episode"]
severity = { short_episode = "error" }

[checks.timestamps]
max_gap_factor = 1.5

[checks.frozen_stream]
max_frozen_seconds = 1.0
pixel_tolerance = 0.5     # mean absolute difference, 0-255 scale

[checks.short_episode]
min_seconds = 1.0

[robot]
urdf = "robot.urdf"       # relative to this file
joint_units = "rad"       # "deg" if the dataset stores joint angles in degrees

[checks.joint_limits]
limits = { left_gripper = [0.0, 1.0] }   # add to or override the URDF, by joint name
tolerance = 0.001

[checks.action_spikes]
max_spike_frames = 2      # a jump that comes back within this many frames is a spike
spike_factor = 10.0       # ...and is larger than 10x the joint's frame-to-frame noise,
range_fraction = 0.5      # half the joint's usual range (5th to 95th percentile),
min_jump = 0.05           # and this
max_step = 0.5            # optional: any single step over this (or { joint = limit })

[checks.embodiment_drift]
fps_tolerance = 0.02

[mcap]                    # topic mapping for raw recordings
state_topic = "/joint_states"
action_topic = "/action"
camera_topics = ["/camera/head"]
fps = 30
```

MCAP support in v1 reads JSON-encoded messages. Numeric topics need an array field (default `position`) and may name their joints in another (default `name`, as in `JointState`); camera topics use `foxglove.CompressedImage`. ROS 2 (CDR) and Protobuf payloads are not decoded yet.

## Writing a check

```python
from wrench_sieve.checks import Check, register

@register
class GripperRange(Check):
    id = "gripper_range"
    title = "Gripper range"

    def run_episode(self, episode, cfg):
        ...  # return a list of self.finding(message, episode=..., t_start=...)
```

Checks implement `run_episode` (called per episode, in parallel), `run_dataset` (called once, before the episodes) and/or `finish` (called once, after them, for checks that compare episodes). A check that has nothing to work with raises `CheckSkipped("reason")` from `run_dataset` or `finish`, and the report lists it as skipped. They read the shared episode model in `wrench_sieve/model.py`, so the same check works on LeRobot and MCAP input.

## Demo data

```
python scripts/make_demo_dataset.py --out demo
```

This writes a clean 20-episode dataset, a copy with six injected faults, that copy as MCAP recordings, and `robot.urdf` with the simulated arm's joint limits. Pass `--urdf demo/robot.urdf` to check the LeRobot copies; `demo/broken_mcap/sieve.toml` already points at it. The tests in `tests/` are built from the same data.

| Episode | Injected fault | Caught by |
| --- | --- | --- |
| 4 | head camera frozen for 3 s | `frozen_stream` |
| 7 | NaN in one joint of the state | `invalid_values` |
| 9 | 0.5 s gap in timestamps | `timestamps` |
| 12 | video ends 30 frames early | `video_alignment` |
| 15 | joint commanded past its limit | `joint_limits` |
| 18 | one-step jump in the gripper action | `action_spikes` (also past the gripper's limit) |

## Tests

```
pytest
```
