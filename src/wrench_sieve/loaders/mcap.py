"""Loader for raw MCAP recordings, one file per episode.

Collection teams usually keep raw recordings (often in S3) and publish a curated
LeRobot subset. Checking the raw files catches problems before conversion.

v1 reads JSON-encoded messages (the encoding Foxglove tools and many custom
loggers use). Topic names come from the ``[mcap]`` section of ``sieve.toml``:

* the state and action topics hold a numeric array under ``state_field`` /
  ``action_field`` (default ``position``);
* camera topics hold ``foxglove.CompressedImage``-style messages. Frames are not
  decoded; Sieve compares a hash of the compressed bytes, which is enough to see
  a driver resending the same frame.

ROS 2 (CDR) and Protobuf payloads are not decoded yet.
"""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import numpy as np
from mcap.reader import make_reader

from ..config import Config
from ..model import Dataset, Episode, Role, Stream, StreamKind


def _files(root: Path) -> list[Path]:
    return [root] if root.is_file() else sorted(root.glob("*.mcap"))


def _vector(payload: dict, field: str) -> list[float]:
    value = payload
    for part in field.split("."):
        value = value[part]
    values = value if isinstance(value, list) else [value]
    # JSON cannot hold NaN, so loggers write null for a missing reading.
    return [float("nan") if v is None else v for v in values]


def load_mcap(root: Path, config: Config) -> Dataset:
    root = Path(root)
    cfg = config.mcap
    files = _files(root)
    issues: list[str] = []
    if not files:
        issues.append("No .mcap files found.")
    if not cfg["camera_topics"]:
        issues.append("No camera_topics set in [mcap] config; camera checks were skipped.")

    roles = {cfg["state_topic"]: (Role.STATE, cfg["state_field"]), cfg["action_topic"]: (Role.ACTION, cfg["action_field"])}

    def load_episode(idx: int) -> Episode:
        path = files[idx]
        numeric: dict[str, tuple[list[int], list[list[float]]]] = {t: ([], []) for t in roles}
        images: dict[str, tuple[list[int], list[bytes]]] = {t: ([], []) for t in cfg["camera_topics"]}
        names: dict[str, list[str]] = {}
        meta: dict = {"bad_messages": 0, "topics": {}}
        with open(path, "rb") as fh:
            reader = make_reader(fh)
            summary = reader.get_summary()
            if summary is not None:
                meta["topics"] = {c.topic: c.message_encoding for c in summary.channels.values()}
            for _schema, channel, message in reader.iter_messages(
                topics=list(roles) + list(cfg["camera_topics"])
            ):
                if channel.message_encoding != "json":
                    meta["bad_messages"] += 1
                    continue
                try:
                    payload = json.loads(message.data)
                except ValueError:
                    meta["bad_messages"] += 1
                    continue
                if channel.topic in numeric:
                    try:
                        vec = _vector(payload, roles[channel.topic][1])
                    except (KeyError, TypeError):
                        meta["bad_messages"] += 1
                        continue
                    numeric[channel.topic][0].append(message.log_time)
                    numeric[channel.topic][1].append(vec)
                    if channel.topic not in names:
                        found = payload.get(cfg.get("names_field") or "name")
                        if isinstance(found, list) and all(isinstance(n, str) for n in found):
                            names[channel.topic] = found
                else:
                    raw = payload.get("data", "")
                    blob = base64.b64decode(raw) if isinstance(raw, str) else bytes(raw)
                    images[channel.topic][0].append(message.log_time)
                    images[channel.topic][1].append(hashlib.sha1(blob).digest())

        starts = [ts[0] for ts, _ in list(numeric.values()) + list(images.values()) if ts]
        t0 = min(starts) if starts else 0
        streams: dict[str, Stream] = {}
        for topic, (ts, vals) in numeric.items():
            if not ts:
                meta.setdefault("missing_topics", []).append(topic)
                continue
            try:
                values = np.asarray(vals, dtype=np.float64)
            except ValueError:
                meta.setdefault("bad_columns", []).append(f"{topic}: vectors change length")
                continue
            if values.ndim == 1:
                values = values.reshape(-1, 1)
            topic_names = names.get(topic)
            streams[topic] = Stream(
                topic, StreamKind.NUMERIC, roles[topic][0], (np.asarray(ts) - t0) / 1e9, values,
                names=topic_names if topic_names and len(topic_names) == values.shape[1] else None,
            )
        for topic, (ts, hashes) in images.items():
            if not ts:
                meta.setdefault("missing_topics", []).append(topic)
                continue
            times = (np.asarray(ts) - t0) / 1e9
            frames = list(zip(times.tolist(), hashes))
            streams[topic] = Stream(
                topic,
                StreamKind.IMAGE,
                Role.CAMERA,
                times,
                frame_loader=lambda frames=frames: iter(frames),
                declared_frames=len(frames),
            )

        fps = cfg.get("fps")
        state = streams.get(cfg["state_topic"])
        if not fps and state is not None and len(state) > 2:
            fps = float(1.0 / np.median(np.diff(state.timestamps)))
        return Episode(index=idx, fps=fps, streams=streams, source=path.name, meta=meta)

    return Dataset(
        root=root,
        format="mcap",
        fps=cfg.get("fps"),
        robot_type=None,
        info={"files": [p.name for p in files]},
        episode_ids=list(range(len(files))),
        load_episode=load_episode,
        load_issues=issues,
    )
