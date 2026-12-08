#!/usr/bin/env python3
"""Generate the Sieve demo data.

Writes three folders under OUT (default ``demo/``):

* ``clean/``        a LeRobotDataset v3.0 of 20 simulated episodes that passes every check
* ``broken/``       the same dataset with six faults injected (table below)
* ``broken_mcap/``  the broken episodes as raw MCAP recordings, one file per episode
* ``robot.urdf``    the simulated arm's joints and limits, for the joint-limit check

| Episode | Fault                                   | Caught by        |
|---------|-----------------------------------------|------------------|
| 4       | head camera frozen for 3 s              | frozen_stream    |
| 7       | NaN in one joint of the state           | invalid_values   |
| 9       | 0.5 s gap in timestamps                 | timestamps       |
| 12      | video ends 30 frames before the data    | video_alignment  |
| 15      | elbow commanded past its joint limit    | joint_limits     |
| 18      | one-step jump in the gripper action     | action_spikes    |

The data are synthetic: a bimanual arm with 7 joints and a gripper per side,
filmed by a 96x96 head camera that renders the arm's pose as coloured blobs.
Everything is seeded, so runs are reproducible.

Joint limits need the URDF: ``sieve check demo/broken --urdf demo/robot.urdf``.
The MCAP folder's ``sieve.toml`` points at it already.

Usage: python scripts/make_demo_dataset.py [--out demo] [--episodes 20]
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import av
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

FPS = 30
H = W = 96
CAMERA = "observation.images.head"
DIM = 16  # 7 joints + gripper, per arm
JOINT_LIMIT = 2.6  # rad, all arm joints
NAMES = [f"{side}_{j}" for side in ("left", "right") for j in [f"joint{i}" for i in range(1, 8)] + ["gripper"]]
TASKS = ["pick up the cube", "place the cube in the bin", "hand the cube to the other arm"]

FAULTS = {
    4: "frozen_camera",
    7: "nan_state",
    9: "timestamp_gap",
    12: "short_video",
    15: "joint_limit",
    18: "action_spike",
}


@dataclass
class EpisodeData:
    index: int
    task: int
    state: np.ndarray
    action: np.ndarray
    timestamps: np.ndarray
    frames: list[np.ndarray]
    notes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- simulation
def simulate(index: int, rng: np.random.Generator) -> EpisodeData:
    n = int(rng.integers(4 * FPS, 7 * FPS))
    t = np.arange(n) / FPS
    phase = rng.uniform(0, 2 * np.pi, DIM)
    amp = rng.uniform(0.2, 0.9, DIM)
    freq = rng.uniform(0.15, 0.45, DIM)
    action = amp * np.sin(2 * np.pi * freq * t[:, None] + phase)
    grip = (np.sin(2 * np.pi * 0.25 * t + rng.uniform(0, 6)) > 0).astype(float)
    action[:, 7], action[:, 15] = grip, 1.0 - grip

    state = np.zeros_like(action)  # first-order lag: the arm follows its command
    state[0] = action[0]
    for k in range(1, n):
        state[k] = state[k - 1] + 0.35 * (action[k - 1] - state[k - 1])

    frames = [render(s) for s in state]
    return EpisodeData(index, int(rng.integers(len(TASKS))), state, action, t.copy(), frames)


def render(state: np.ndarray) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W]
    img = np.zeros((H, W, 3), np.float32)
    img[..., 0] = 40 + 30 * yy / H
    img[..., 1] = 50 + 20 * xx / W
    img[..., 2] = 70
    for side, color in ((0, (230, 120, 60)), (8, (60, 160, 230))):
        cx = W / 2 + 28 * np.sin(state[side]) + (-14 if side == 0 else 14)
        cy = H / 2 + 28 * np.sin(state[side + 1])
        r = 7 + 4 * state[side + 7]
        blob = ((xx - cx) ** 2 + (yy - cy) ** 2) < r * r
        img[blob] = color
    return img.clip(0, 255).astype(np.uint8)


def inject(ep: EpisodeData, fault: str) -> None:
    n = len(ep.timestamps)
    if fault == "frozen_camera":
        start = FPS  # 1.0 s
        for k in range(start, min(n, start + 3 * FPS)):
            ep.frames[k] = ep.frames[start].copy()
        ep.notes.append("head camera frozen from 1.0 s to 4.0 s")
    elif fault == "nan_state":
        k = 2 * FPS
        ep.state[k : k + 10, 3] = np.nan
        ep.notes.append("NaN in left_joint4 for 10 frames at 2.0 s")
    elif fault == "timestamp_gap":
        k = 2 * FPS
        ep.timestamps[k:] += 0.5
        ep.notes.append("0.5 s jump in timestamps at 2.0 s")
    elif fault == "short_video":
        ep.frames = ep.frames[:-30]
        ep.notes.append("video ends 30 frames before the data")
    elif fault == "joint_limit":
        k = 2 * FPS
        ep.action[k : k + 15, 3] = JOINT_LIMIT + 0.6
        ep.notes.append(f"left_joint4 commanded to {JOINT_LIMIT + 0.6:.1f} rad (limit {JOINT_LIMIT}) at 2.0 s")
    elif fault == "action_spike":
        k = int(1.5 * FPS)
        ep.action[k, 15] += 4.0
        ep.notes.append("one-frame jump of 4.0 in right_gripper action at 1.5 s")


# --------------------------------------------------------------------------- LeRobot v3.0 writer
def write_lerobot(root: Path, episodes: list[EpisodeData]) -> None:
    if root.exists():
        shutil.rmtree(root)
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    video_dir = root / "videos" / CAMERA / "chunk-000"
    video_dir.mkdir(parents=True)

    rows, ep_rows = [], []
    global_index, video_frames = 0, 0
    with av.open(str(video_dir / "file-000.mp4"), mode="w") as container:
        vs = container.add_stream("libx264", rate=FPS)
        vs.width, vs.height, vs.pix_fmt = W, H, "yuv420p"
        vs.options = {"crf": "18", "g": "30"}
        for ep in episodes:
            n = len(ep.timestamps)
            for k in range(n):
                rows.append({
                    "observation.state": ep.state[k].astype(np.float32),
                    "action": ep.action[k].astype(np.float32),
                    "timestamp": np.float32(ep.timestamps[k]),
                    "frame_index": k,
                    "episode_index": ep.index,
                    "index": global_index + k,
                    "task_index": ep.task,
                })
            v_from = video_frames / FPS
            for img in ep.frames:
                frame = av.VideoFrame.from_ndarray(img, format="rgb24")
                frame.pts = video_frames
                for packet in vs.encode(frame):
                    container.mux(packet)
                video_frames += 1
            ep_rows.append({
                "episode_index": ep.index,
                "tasks": [TASKS[ep.task]],
                "length": n,
                "data/chunk_index": 0,
                "data/file_index": 0,
                "dataset_from_index": global_index,
                "dataset_to_index": global_index + n,
                f"videos/{CAMERA}/chunk_index": 0,
                f"videos/{CAMERA}/file_index": 0,
                f"videos/{CAMERA}/from_timestamp": v_from,
                f"videos/{CAMERA}/to_timestamp": video_frames / FPS,
                "meta/episodes/chunk_index": 0,
                "meta/episodes/file_index": 0,
                **episode_stats("observation.state", ep.state),
                **episode_stats("action", ep.action),
            })
            global_index += n
        for packet in vs.encode():
            container.mux(packet)

    vec = pa.list_(pa.float32())
    table = pa.table({
        "observation.state": pa.array([r["observation.state"] for r in rows], type=vec),
        "action": pa.array([r["action"] for r in rows], type=vec),
        "timestamp": pa.array([r["timestamp"] for r in rows], type=pa.float32()),
        "frame_index": pa.array([r["frame_index"] for r in rows], type=pa.int64()),
        "episode_index": pa.array([r["episode_index"] for r in rows], type=pa.int64()),
        "index": pa.array([r["index"] for r in rows], type=pa.int64()),
        "task_index": pa.array([r["task_index"] for r in rows], type=pa.int64()),
    })
    pq.write_table(table, root / "data" / "chunk-000" / "file-000.parquet")
    pd.DataFrame(ep_rows).to_parquet(root / "meta" / "episodes" / "chunk-000" / "file-000.parquet", index=False)
    pd.DataFrame({"task_index": range(len(TASKS))}, index=pd.Index(TASKS, name="task")).to_parquet(
        root / "meta" / "tasks.parquet"
    )

    vector = {"dtype": "float32", "shape": [DIM], "names": NAMES}
    info = {
        "codebase_version": "v3.0",
        "robot_type": "sim_bimanual_7dof",
        "total_episodes": len(episodes),
        "total_frames": global_index,
        "total_tasks": len(TASKS),
        "chunks_size": 1000,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 200,
        "fps": FPS,
        "splits": {"train": f"0:{len(episodes)}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {
            "observation.state": vector,
            "action": vector,
            CAMERA: {
                "dtype": "video",
                "shape": [H, W, 3],
                "names": ["height", "width", "channels"],
                "info": {"video.fps": FPS, "video.codec": "h264", "video.pix_fmt": "yuv420p"},
            },
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        },
    }
    (root / "meta" / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    # Plain mean/std, as LeRobot computes them: a NaN in one episode poisons the dataset stats.
    stats = {
        key: {k.rsplit("/", 1)[1]: v for k, v in episode_stats(key, np.concatenate([getattr(e, attr) for e in episodes])).items()}
        for key, attr in (("observation.state", "state"), ("action", "action"))
    }
    stats = {k: {s: np.asarray(v).tolist() for s, v in d.items()} for k, d in stats.items()}
    (root / "meta" / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")


def episode_stats(key: str, values: np.ndarray) -> dict:
    """LeRobot v3.0 per-episode stats columns: stats/<feature>/<min|max|mean|std|count>."""
    v = values.astype(np.float64)
    return {
        f"stats/{key}/min": v.min(axis=0),
        f"stats/{key}/max": v.max(axis=0),
        f"stats/{key}/mean": v.mean(axis=0),
        f"stats/{key}/std": v.std(axis=0),
        f"stats/{key}/count": np.asarray([len(v)]),
    }


# --------------------------------------------------------------------------- MCAP writer
def write_mcap(root: Path, episodes: list[EpisodeData]) -> None:
    from mcap.writer import Writer
    from PIL import Image

    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    vec_schema = json.dumps({"type": "object", "properties": {"name": {"type": "array"}, "position": {"type": "array"}}}).encode()
    img_schema = json.dumps({
        "type": "object",
        "properties": {"timestamp": {"type": "object"}, "frame_id": {"type": "string"}, "format": {"type": "string"}, "data": {"type": "string", "contentEncoding": "base64"}},
    }).encode()
    for ep in episodes:
        with open(root / f"episode_{ep.index:03d}.mcap", "wb") as fh:
            w = Writer(fh)
            w.start(profile="", library="sieve-demo")
            js = w.register_schema(name="JointState", encoding="jsonschema", data=vec_schema)
            ims = w.register_schema(name="foxglove.CompressedImage", encoding="jsonschema", data=img_schema)
            ch_state = w.register_channel(topic="/joint_states", message_encoding="json", schema_id=js)
            ch_action = w.register_channel(topic="/action", message_encoding="json", schema_id=js)
            ch_cam = w.register_channel(topic="/camera/head", message_encoding="json", schema_id=ims)
            base_ns = 1_764_000_000_000_000_000 + ep.index * 10**12
            for k, t in enumerate(ep.timestamps):
                ns = base_ns + int(round(t * 1e9))
                state = [None if np.isnan(v) else float(v) for v in ep.state[k]]
                # JSON has no NaN; loggers typically write null, which Sieve reads as NaN.
                w.add_message(ch_state, log_time=ns, publish_time=ns, data=json.dumps({"name": NAMES, "position": state}).encode())
                w.add_message(ch_action, log_time=ns, publish_time=ns, data=json.dumps({"name": NAMES, "position": ep.action[k].tolist()}).encode())
                if k < len(ep.frames):
                    buf = io.BytesIO()
                    Image.fromarray(ep.frames[k]).save(buf, format="JPEG", quality=90)
                    payload = base64.b64encode(buf.getvalue()).decode()
                    msg = {"timestamp": {"sec": ns // 10**9, "nsec": ns % 10**9}, "frame_id": "head", "format": "jpeg", "data": payload}
                    w.add_message(ch_cam, log_time=ns, publish_time=ns, data=json.dumps(msg).encode())
            w.finish()
    (root / "sieve.toml").write_text(
        '[robot]\nurdf = "../robot.urdf"\n\n'
        '[mcap]\nstate_topic = "/joint_states"\naction_topic = "/action"\ncamera_topics = ["/camera/head"]\nfps = 30\n'
    )


# --------------------------------------------------------------------------- URDF
def write_urdf(path: Path) -> None:
    """A chain of links per arm: revolute joints within +/-JOINT_LIMIT, a 0..1 prismatic gripper."""
    lines = ['<?xml version="1.0"?>', '<robot name="sim_bimanual_7dof">', '  <link name="base"/>']
    for side in ("left", "right"):
        parent = "base"
        for j in [f"joint{i}" for i in range(1, 8)] + ["gripper"]:
            name, child = f"{side}_{j}", f"{side}_{j}_link"
            kind, lo, hi = ("prismatic", 0.0, 1.0) if j == "gripper" else ("revolute", -JOINT_LIMIT, JOINT_LIMIT)
            lines += [
                f'  <link name="{child}"/>',
                f'  <joint name="{name}" type="{kind}">',
                f'    <parent link="{parent}"/><child link="{child}"/><axis xyz="0 0 1"/>',
                f'    <limit lower="{lo}" upper="{hi}" effort="10" velocity="3"/>',
                "  </joint>",
            ]
            parent = child
    lines.append("</robot>")
    path.write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="demo")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--no-mcap", action="store_true")
    args = parser.parse_args()
    out = Path(args.out)

    out.mkdir(parents=True, exist_ok=True)
    write_urdf(out / "robot.urdf")
    rng = np.random.default_rng(args.seed)
    clean = [simulate(i, rng) for i in range(args.episodes)]
    write_lerobot(out / "clean", clean)

    rng = np.random.default_rng(args.seed)
    broken = [simulate(i, rng) for i in range(args.episodes)]
    for ep in broken:
        if ep.index in FAULTS:
            inject(ep, FAULTS[ep.index])
    write_lerobot(out / "broken", broken)
    if not args.no_mcap:
        write_mcap(out / "broken_mcap", broken)

    manifest = {str(ep.index): ep.notes for ep in broken if ep.notes}
    (out / "faults.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {out / 'clean'}, {out / 'broken'}" + ("" if args.no_mcap else f", {out / 'broken_mcap'}") + f", {out / 'robot.urdf'}")
    for idx, notes in manifest.items():
        print(f"  episode {idx:>2}: {'; '.join(notes)}")


if __name__ == "__main__":
    main()
