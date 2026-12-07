# Sieve

[![codecov](https://codecov.io/gh/WrenchRobotics/wrench-sieve/graph/badge.svg?branch=main)](https://codecov.io/gh/WrenchRobotics/wrench-sieve)

Health checks for robot manipulation datasets, by [Wrench Robotics](https://wrenchrobotics.com).

Sieve finds corrupted, misaligned and broken episodes in a dataset before it reaches the Hugging Face Hub. It reads **LeRobotDataset v3.0** and raw **MCAP** recordings. `sieve check` writes a report; `sieve push` runs the same checks and uploads only what passes.

```
$ sieve check demo/broken
Sieve 0.1.0.dev0  ·  LeRobotDataset v3.0  ·  20 episodes  ·  6 checks

  ✓ 16 passed    ✗ 4 with errors    ! 0 with warnings only

  timestamps  (1 error)
    ✗     ep 9  Gap of 533 ms in data rows at 1.97 s (expected about 33 ms).
  invalid_values  (1 error)
    ✗     ep 7  NaN in observation.state (dims [3]) for 10 frames from 2.00 s.
  frozen_stream  (1 error)
    ✗     ep 4  observation.images.head stopped changing for 2.97 s while the commanded action kept changing.
  video_alignment  (1 error)
    ✗    ep 12  observation.images.head has 155 frames for 185 data rows (30 frames short).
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
                 [--report-dir DIR] [--fail-on error|warning] [--jobs N]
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
                [--fail-on error|warning] [--report-dir DIR] [--dry-run]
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

Planned next: joint limits, action spikes, embodiment drift, self-collision.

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

[mcap]                    # topic mapping for raw recordings
state_topic = "/joint_states"
action_topic = "/action"
camera_topics = ["/camera/head"]
fps = 30
```

MCAP support in v1 reads JSON-encoded messages. Numeric topics need an array field (default `position`); camera topics use `foxglove.CompressedImage`. ROS 2 (CDR) and Protobuf payloads are not decoded yet.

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

Checks implement `run_episode` (called per episode, in parallel) and/or `run_dataset` (called once). They read the shared episode model in `wrench_sieve/model.py`, so the same check works on LeRobot and MCAP input.

## Demo data

```
python scripts/make_demo_dataset.py --out demo
```

This writes a clean 20-episode dataset, a copy with six injected faults, and that copy as MCAP recordings. The tests in `tests/` are built from the same data.

| Episode | Injected fault | Caught by |
| --- | --- | --- |
| 4 | head camera frozen for 3 s | `frozen_stream` |
| 7 | NaN in one joint of the state | `invalid_values` |
| 9 | 0.5 s gap in timestamps | `timestamps` |
| 12 | video ends 30 frames early | `video_alignment` |
| 15 | joint commanded past its limit | planned: `joint_limits` |
| 18 | one-step jump in the gripper action | planned: `action_spikes` |

## Tests

```
pytest
```
