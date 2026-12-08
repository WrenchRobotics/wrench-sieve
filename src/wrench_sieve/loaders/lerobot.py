"""Loader for LeRobotDataset v3.0.

Layout (see LeRobot's ``lerobot/datasets/utils.py``)::

    meta/info.json
    meta/tasks.parquet
    meta/episodes/chunk-XXX/file-XXX.parquet   one row per episode
    data/chunk-XXX/file-XXX.parquet            many episodes concatenated
    videos/<video_key>/chunk-XXX/file-XXX.mp4  many episodes concatenated

Episode rows carry ``data/chunk_index``, ``data/file_index``,
``dataset_from_index``, ``dataset_to_index``, ``length`` and, per camera,
``videos/<key>/chunk_index``, ``file_index``, ``from_timestamp`` and
``to_timestamp``. Episodes are located through that metadata, never by file name.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..model import Dataset, Episode, Role, Stream, StreamKind
from ..video import video_segment_loader

SUPPORTED_VERSION = "v3.0"
BOOKKEEPING_COLUMNS = {"timestamp", "frame_index", "episode_index", "index", "task_index"}


def _role_for(name: str) -> Role:
    if name == "action" or name.startswith("action."):
        return Role.ACTION
    if name == "observation.state" or name.startswith("observation.state."):
        return Role.STATE
    return Role.OTHER


def _stack(column: pd.Series) -> np.ndarray:
    first = column.iloc[0] if len(column) else None
    if first is not None and np.ndim(first) == 0:
        return column.to_numpy(dtype=np.float64).reshape(-1, 1)
    return np.stack([np.asarray(v, dtype=np.float64) for v in column.to_numpy()])


def _names(feature: dict, width: int) -> list[str] | None:
    """Joint names from info.json: a list, or a dict holding one list (older datasets)."""
    names = feature.get("names")
    if isinstance(names, dict):
        lists = [v for v in names.values() if isinstance(v, list)]
        names = lists[0] if len(lists) == 1 else None
    if isinstance(names, list) and len(names) == width and all(isinstance(n, str) for n in names):
        return list(names)
    return None


def load_lerobot(root: Path) -> Dataset:
    root = Path(root)
    issues: list[str] = []
    info = json.loads((root / "meta" / "info.json").read_text())

    version = info.get("codebase_version")
    if version != SUPPORTED_VERSION:
        issues.append(
            f"codebase_version is {version!r}; Sieve supports LeRobotDataset {SUPPORTED_VERSION} only."
        )

    episode_files = sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    if not episode_files:
        issues.append("No episode metadata found under meta/episodes/.")
        episodes_df = pd.DataFrame(columns=["episode_index", "length"])
    else:
        episodes_df = pd.concat([pd.read_parquet(p) for p in episode_files], ignore_index=True)
        episodes_df = episodes_df.sort_values("episode_index").reset_index(drop=True)

    fps = info.get("fps")
    features: dict = info.get("features", {})
    video_keys = [k for k, f in features.items() if f.get("dtype") == "video"]
    numeric_keys = [
        k
        for k, f in features.items()
        if k not in BOOKKEEPING_COLUMNS and f.get("dtype") in ("float32", "float64")
    ]
    data_tpl = info.get("data_path", "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet")
    video_tpl = info.get("video_path") or "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"

    @lru_cache(maxsize=4)
    def read_data_file(chunk: int, file: int) -> pd.DataFrame | None:
        path = root / data_tpl.format(chunk_index=chunk, file_index=file)
        if not path.is_file():
            return None
        return pd.read_parquet(path)

    rows = {int(r["episode_index"]): r for r in episodes_df.to_dict("records")}

    def load_episode(idx: int) -> Episode:
        row = rows[idx]
        chunk, file = int(row["data/chunk_index"]), int(row["data/file_index"])
        source = data_tpl.format(chunk_index=chunk, file_index=file)
        frame = read_data_file(chunk, file)
        meta: dict = {"episode_row": row, "missing": []}
        streams: dict[str, Stream] = {}
        if frame is None:
            meta["missing"].append(source)
            ep_df = pd.DataFrame()
        else:
            ep_df = frame[frame["episode_index"] == idx].sort_values("frame_index")
        timestamps = (
            ep_df["timestamp"].to_numpy(dtype=np.float64) if "timestamp" in ep_df else np.zeros(0)
        )
        meta["dataset_index"] = ep_df["index"].to_numpy() if "index" in ep_df else None

        for key in numeric_keys:
            if key not in ep_df:
                meta.setdefault("missing_columns", []).append(key)
                continue
            try:
                values = _stack(ep_df[key])
            except ValueError as exc:  # ragged rows
                meta.setdefault("bad_columns", []).append(f"{key}: {exc}")
                continue
            streams[key] = Stream(
                key, StreamKind.NUMERIC, _role_for(key), timestamps, values,
                names=_names(features[key], values.shape[1]),
            )

        for key in video_keys:
            prefix = f"videos/{key}/"
            if prefix + "chunk_index" not in row:
                meta.setdefault("missing_columns", []).append(prefix + "chunk_index")
                continue
            path = root / video_tpl.format(
                video_key=key,
                chunk_index=int(row[prefix + "chunk_index"]),
                file_index=int(row[prefix + "file_index"]),
            )
            t0, t1 = float(row[prefix + "from_timestamp"]), float(row[prefix + "to_timestamp"])
            declared = int(round((t1 - t0) * fps)) if fps else None
            if not path.is_file():
                meta["missing"].append(str(path.relative_to(root)))
                continue
            streams[key] = Stream(
                key,
                StreamKind.IMAGE,
                Role.CAMERA,
                timestamps=timestamps,  # LeRobot aligns frames to data rows
                frame_loader=video_segment_loader(path, t0, t1, fps),
                declared_frames=declared,
            )

        return Episode(
            index=idx,
            fps=fps,
            streams=streams,
            source=source,
            length=int(row["length"]) if "length" in row else None,
            meta=meta,
        )

    return Dataset(
        root=root,
        format="lerobot",
        fps=fps,
        robot_type=info.get("robot_type"),
        info=info,
        episode_ids=sorted(rows),
        load_episode=load_episode,
        load_issues=issues,
        extra={"episodes": episodes_df, "read_data_file": read_data_file, "data_path": data_tpl},
    )
