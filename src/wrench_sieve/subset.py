"""Build the folder ``sieve push`` uploads: the whole dataset, or a copy without some episodes.

The folder is a staging area. Files Sieve does not change are linked to the
originals (symlinks, or copies where links are not possible), so building it is
cheap even for large datasets. Hidden files and folders such as ``.sieve/`` are
left out.

For LeRobotDataset v3.0, dropping episodes means rewriting every file that
carries episode or row numbers, so the copy loads like any other dataset:

* ``data/**.parquet``: rows of dropped episodes removed, ``episode_index``
  renumbered to 0..N-1 and ``index`` renumbered to stay contiguous;
* ``meta/episodes/**.parquet``: the same renumbering, plus new
  ``dataset_from_index`` / ``dataset_to_index``;
* ``meta/info.json``: new ``total_episodes``, ``total_frames`` and ``splits``;
* ``meta/stats.json``: recomputed from the kept episodes' ``stats/*`` columns, so
  a NaN in a dropped episode no longer poisons normalization.

Video files are shared by many episodes, and cutting them needs a re-encode, so
they are linked unchanged: dropped episodes' frames stay in the MP4s, but no
episode points at them. A video file used only by dropped episodes is left out.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


@dataclass
class Subset:
    root: Path
    episode_map: dict[int, int]  # original index -> index in the staged copy
    excluded: list[int]
    notes: list[str] = field(default_factory=list)


def _visible_files(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    return sorted(
        p for p in root.rglob("*") if p.is_file() and not any(part.startswith(".") for part in p.relative_to(root).parts)
    )


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(src.resolve(), dst)
    except OSError:  # e.g. Windows without symlink rights
        shutil.copy2(src, dst)


def _reset(dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)


def stage(src: Path, dst: Path, fmt: str, episode_ids: list[int], exclude: set[int] | None = None) -> Subset:
    """Write the upload folder for ``src`` into ``dst``, leaving out ``exclude``."""
    exclude = set(exclude or ()) & set(episode_ids)
    _reset(dst)
    if fmt == "lerobot" and exclude:
        return _lerobot_subset(Path(src), dst, exclude)
    if fmt == "mcap" and exclude:
        return _mcap_subset(Path(src), dst, episode_ids, exclude)
    src = Path(src)
    for p in _visible_files(src):
        link(p, dst / (p.name if src.is_file() else p.relative_to(src)))
    return Subset(dst, {i: i for i in episode_ids}, [])


# --------------------------------------------------------------------------- MCAP
def _mcap_subset(src: Path, dst: Path, episode_ids: list[int], exclude: set[int]) -> Subset:
    # The MCAP loader numbers episodes by the sorted file list; keep that order.
    files = [src] if src.is_file() else sorted(src.glob("*.mcap"))
    keep = [i for i in episode_ids if i not in exclude]
    for i in keep:
        link(files[i], dst / files[i].name)
    if src.is_dir():
        for p in _visible_files(src):
            if p.suffix != ".mcap":
                link(p, dst / p.relative_to(src))
    return Subset(dst, {old: new for new, old in enumerate(keep)}, sorted(exclude))


# --------------------------------------------------------------------------- LeRobot v3.0
def _remap(values: np.ndarray, mapping: dict[int, int]) -> np.ndarray:
    return np.fromiter((mapping[int(v)] for v in values), dtype=np.int64, count=len(values))


def _replace(table: pa.Table, name: str, values: np.ndarray) -> pa.Table:
    i = table.schema.get_field_index(name)
    return table.set_column(i, table.schema.field(i), pa.array(values, type=table.schema.field(i).type))


def _lerobot_subset(src: Path, dst: Path, exclude: set[int]) -> Subset:
    info = json.loads((src / "meta" / "info.json").read_text())
    notes: list[str] = []
    rewritten: set[Path] = {src / "meta" / "info.json"}

    episode_files = sorted((src / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    episodes = [(p, pq.read_table(p)) for p in episode_files]
    all_ids = sorted(int(i) for _, t in episodes for i in t.column("episode_index").to_pylist())
    keep = [i for i in all_ids if i not in exclude]
    mapping = {old: new for new, old in enumerate(keep)}
    keep_arr = np.asarray(keep, dtype=np.int64)

    # Data files, in the order LeRobot concatenates them (sorted paths), so the
    # renumbered ``index`` column matches each row's position in the dataset.
    ranges: dict[int, list[int]] = {}
    total = 0
    for path in sorted((src / "data").glob("**/*.parquet")):
        rewritten.add(path)
        table = pq.read_table(path)
        ep = table.column("episode_index").to_numpy()
        table = table.filter(pa.array(np.isin(ep, keep_arr)))
        if table.num_rows == 0:
            continue
        new_ep = _remap(table.column("episode_index").to_numpy(), mapping)
        table = _replace(table, "episode_index", new_ep)
        if "index" in table.column_names:
            table = _replace(table, "index", np.arange(total, total + table.num_rows, dtype=np.int64))
        for e in np.unique(new_ep):
            rows = np.flatnonzero(new_ep == e) + total
            lo, hi = ranges.get(int(e), [rows[0], rows[-1] + 1])
            ranges[int(e)] = [min(lo, int(rows[0])), max(hi, int(rows[-1]) + 1)]
        total += table.num_rows
        out = dst / path.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, out)

    # Episode metadata.
    kept_rows: list[dict] = []
    for path, table in episodes:
        rewritten.add(path)
        ep = table.column("episode_index").to_numpy()
        table = table.filter(pa.array(np.isin(ep, keep_arr)))
        if table.num_rows == 0:
            continue
        new_ep = _remap(table.column("episode_index").to_numpy(), mapping)
        table = _replace(table, "episode_index", new_ep)
        for col, k in (("dataset_from_index", 0), ("dataset_to_index", 1)):
            if col in table.column_names:
                table = _replace(table, col, np.asarray([ranges[int(e)][k] for e in new_ep], dtype=np.int64))
        kept_rows += table.to_pylist()
        out = dst / path.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, out)

    # Video files: link only those a kept episode still points to.
    video_tpl = info.get("video_path")
    video_keys = [k for k, f in info.get("features", {}).items() if f.get("dtype") == "video"]
    used_videos: set[Path] = set()
    all_videos = set((src / "videos").glob("**/*.mp4")) if (src / "videos").is_dir() else set()
    if video_tpl:
        for row in kept_rows:
            for key in video_keys:
                chunk, file = row.get(f"videos/{key}/chunk_index"), row.get(f"videos/{key}/file_index")
                if chunk is not None and file is not None:
                    used_videos.add(src / video_tpl.format(video_key=key, chunk_index=int(chunk), file_index=int(file)))
    else:
        used_videos = all_videos
    rewritten |= all_videos - used_videos
    if used_videos and any(int(i) in exclude for i in all_ids):
        notes.append(
            "Video files are uploaded unchanged: frames of excluded episodes remain inside shared MP4 files, "
            "but no episode points to them."
        )

    # info.json
    info["total_episodes"] = len(keep)
    info["total_frames"] = total
    old_splits = info.get("splits") or {}
    if set(old_splits) - {"train"}:
        notes.append(f"Splits {sorted(old_splits)} were replaced by a single train split.")
    info["splits"] = {"train": f"0:{len(keep)}"}
    (dst / "meta").mkdir(parents=True, exist_ok=True)
    (dst / "meta" / "info.json").write_text(json.dumps(info, indent=4) + "\n")

    # stats.json
    stats_path = src / "meta" / "stats.json"
    if stats_path.is_file():
        stats = _aggregate_stats(kept_rows)
        if stats:
            rewritten.add(stats_path)
            (dst / "meta" / "stats.json").write_text(json.dumps(stats, indent=4) + "\n")
        else:
            notes.append("meta/stats.json was kept as is: episodes carry no stats/* columns to recompute it from.")

    for p in _visible_files(src):
        if p not in rewritten:
            link(p, dst / p.relative_to(src))

    return Subset(dst, mapping, sorted(exclude & set(all_ids)), notes)


def _aggregate_stats(rows: list[dict]) -> dict:
    """Combine per-episode ``stats/<feature>/<stat>`` columns into dataset stats."""
    features: dict[str, set[str]] = {}
    for key in rows[0] if rows else {}:
        if key.startswith("stats/"):
            _, rest = key.split("/", 1)
            feature, stat = rest.rsplit("/", 1)
            features.setdefault(feature, set()).add(stat)

    out: dict[str, dict] = {}
    for feature, stats in features.items():
        if "count" not in stats:
            continue

        def col(stat: str) -> list[np.ndarray]:
            return [np.asarray(r[f"stats/{feature}/{stat}"], dtype=np.float64) for r in rows]

        counts = np.asarray([float(np.asarray(c).reshape(-1)[0]) for c in col("count")])
        total = counts.sum()
        if total <= 0:
            continue
        w = counts / total

        def weighted(values: list[np.ndarray]) -> np.ndarray:
            return sum(wi * v for wi, v in zip(w, values))

        agg: dict[str, object] = {"count": [int(total)]}
        if "min" in stats:
            agg["min"] = np.minimum.reduce(col("min")).tolist()
        if "max" in stats:
            agg["max"] = np.maximum.reduce(col("max")).tolist()
        if "mean" in stats:
            means = col("mean")
            mean = weighted(means)
            agg["mean"] = mean.tolist()
            if "std" in stats:
                second = weighted([s**2 + m**2 for s, m in zip(col("std"), means)])
                agg["std"] = np.sqrt(np.maximum(second - mean**2, 0.0)).tolist()
        for stat in sorted(stats - {"count", "min", "max", "mean", "std"}):
            # Quantiles cannot be combined exactly from per-episode values; a
            # count-weighted mean is a close, cheap approximation.
            agg[stat] = weighted(col(stat)).tolist()
        out[feature] = agg
    return out
