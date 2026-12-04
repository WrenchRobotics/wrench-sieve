"""The six core checks. They need only the dataset files: no URDF, no robot model."""

from __future__ import annotations

import numpy as np

from ..model import Dataset, Episode, Finding, Role, Severity, StreamKind, runs_of_true
from ..video import VideoDecodeError
from .base import Check, register

MAX_FINDINGS_PER_STREAM = 5


def _fmt_t(t: float) -> str:
    return f"{t:.2f} s"


# --------------------------------------------------------------------------- #
@register
class SchemaCheck(Check):
    id = "schema"
    title = "Schema and metadata"

    def run_dataset(self, dataset: Dataset, cfg: dict) -> list[Finding]:
        out = [self.finding(msg) for msg in dataset.load_issues]
        if dataset.format == "lerobot":
            out += self._lerobot(dataset)
        return out

    def _lerobot(self, ds: Dataset) -> list[Finding]:
        out: list[Finding] = []
        info, eps = ds.info, ds.extra["episodes"]
        if eps.empty:
            return out

        if info.get("total_episodes") != len(eps):
            out.append(self.finding(
                f"info.json says total_episodes={info.get('total_episodes')}, but meta/episodes lists {len(eps)}."
            ))
        if "length" in eps and info.get("total_frames") != int(eps["length"].sum()):
            out.append(self.finding(
                f"info.json says total_frames={info.get('total_frames')}, but episode lengths sum to {int(eps['length'].sum())}."
            ))

        features = info.get("features", {})
        data_columns = [k for k, f in features.items() if f.get("dtype") not in ("video", "image")]
        counts: dict[int, int] = {}
        for (chunk, file), _ in eps.groupby(["data/chunk_index", "data/file_index"]):
            rel = ds.extra["data_path"].format(chunk_index=int(chunk), file_index=int(file))
            frame = ds.extra["read_data_file"](int(chunk), int(file))
            if frame is None:
                out.append(self.finding(f"Data file {rel} is missing."))
                continue
            missing = [c for c in data_columns if c not in frame.columns]
            if missing:
                out.append(self.finding(f"{rel} lacks columns declared in info.json: {', '.join(missing)}."))
            for key in data_columns:
                shape = features[key].get("shape")
                if key not in frame.columns or not shape or len(frame) == 0:
                    continue
                first = frame[key].iloc[0]
                width = 1 if np.ndim(first) == 0 else len(first)
                if int(np.prod(shape)) != width:
                    out.append(self.finding(
                        f"{rel}: column {key} has width {width}, but info.json declares shape {list(shape)}."
                    ))
            for ep_idx, n in frame["episode_index"].value_counts().items():
                counts[int(ep_idx)] = counts.get(int(ep_idx), 0) + int(n)

        for row in eps.to_dict("records"):
            idx, length = int(row["episode_index"]), int(row.get("length", -1))
            span = int(row["dataset_to_index"]) - int(row["dataset_from_index"])
            if span != length:
                out.append(self.finding(
                    f"Metadata length is {length}, but its index range covers {span} rows.", episode=idx
                ))
            if idx in counts and counts[idx] != length:
                out.append(self.finding(
                    f"Metadata says {length} frames, but the data file holds {counts[idx]}.", episode=idx
                ))
            elif idx not in counts and not any("missing" in f.message for f in out):
                out.append(self.finding("Episode has no rows in its data file.", episode=idx))
        return out

    def run_episode(self, ep: Episode, cfg: dict) -> list[Finding]:
        out: list[Finding] = []
        for path in ep.meta.get("missing", []):
            if path.endswith(".mp4"):
                out.append(self.finding(f"Video file {path} is missing.", episode=ep.index))
        for col in ep.meta.get("bad_columns", []):
            out.append(self.finding(f"Unreadable column {col}.", episode=ep.index))
        for topic in ep.meta.get("missing_topics", []):
            out.append(self.finding(f"Topic {topic} has no messages.", episode=ep.index, stream=topic))
        if ep.meta.get("bad_messages"):
            out.append(self.finding(
                f"{ep.meta['bad_messages']} messages could not be decoded (Sieve v1 reads JSON-encoded MCAP).",
                episode=ep.index,
                severity=Severity.WARNING,
            ))
        return out


# --------------------------------------------------------------------------- #
@register
class TimestampCheck(Check):
    id = "timestamps"
    title = "Timestamps"

    def run_episode(self, ep: Episode, cfg: dict) -> list[Finding]:
        """One finding per problem, even when every stream shares it (a whole-recorder stall)."""
        merged: dict[tuple, Finding] = {}
        for f in self._per_stream(ep, cfg):
            key = (f.message.split(" in ")[0], None if f.t_start is None else round(f.t_start, 2))
            if key in merged:
                merged[key].message = merged[key].message.replace(
                    f" in {merged[key].stream} ", f" in {merged[key].stream}, {f.stream} ", 1
                )
                merged[key].stream = f"{merged[key].stream}, {f.stream}"
            else:
                merged[key] = f
        return list(merged.values())

    def _per_stream(self, ep: Episode, cfg: dict) -> list[Finding]:
        out: list[Finding] = []
        seen: set[int] = set()
        factor = float(cfg.get("max_gap_factor", 1.5))
        for stream in ep.streams.values():
            ts = stream.timestamps
            if id(ts) in seen or len(ts) < 2:
                continue
            seen.add(id(ts))
            dt = np.diff(ts)
            label = "data rows" if ep.meta.get("episode_row") is not None and stream.kind == StreamKind.NUMERIC else stream.name
            period = 1.0 / ep.fps if ep.fps else float(np.median(dt))
            if stream.kind == StreamKind.IMAGE and ep.meta.get("episode_row") is None:
                period = float(np.median(dt))  # cameras in MCAP run at their own rate

            back = np.flatnonzero(dt <= 0)
            for i in back[:MAX_FINDINGS_PER_STREAM]:
                kind = "repeats" if dt[i] == 0 else "goes backwards"
                out.append(self.finding(
                    f"Timestamp {kind} in {label} at {_fmt_t(ts[i])} (step {dt[i] * 1000:+.1f} ms).",
                    episode=ep.index, t_start=ts[i], t_end=ts[i + 1], stream=stream.name,
                ))
            gaps = np.flatnonzero(dt > factor * period)
            for i in gaps[:MAX_FINDINGS_PER_STREAM]:
                out.append(self.finding(
                    f"Gap of {dt[i] * 1000:.0f} ms in {label} at {_fmt_t(ts[i])} "
                    f"(expected about {period * 1000:.0f} ms).",
                    episode=ep.index, t_start=ts[i], t_end=ts[i + 1], stream=stream.name,
                ))
            extra = len(back) + len(gaps) - 2 * MAX_FINDINGS_PER_STREAM
            if extra > 0:
                out.append(self.finding(f"{extra} more timestamp problems in {label}.", episode=ep.index, stream=stream.name))
        return out


# --------------------------------------------------------------------------- #
@register
class InvalidValueCheck(Check):
    id = "invalid_values"
    title = "Invalid values"

    def run_episode(self, ep: Episode, cfg: dict) -> list[Finding]:
        out: list[Finding] = []
        for stream in ep.streams.values():
            if stream.kind != StreamKind.NUMERIC or stream.values is None:
                continue
            bad = ~np.isfinite(stream.values)
            if not bad.any():
                continue
            ts = stream.timestamps
            for start, end in runs_of_true(bad.any(axis=1))[:MAX_FINDINGS_PER_STREAM]:
                cols = np.flatnonzero(bad[start:end].any(axis=0)).tolist()
                kinds = sorted({"NaN" if np.isnan(v) else "inf" for v in stream.values[start:end][bad[start:end]]})
                out.append(self.finding(
                    f"{'/'.join(kinds)} in {stream.name} (dims {cols}) for {end - start} frames from {_fmt_t(ts[start])}.",
                    episode=ep.index, t_start=ts[start], t_end=ts[end - 1], stream=stream.name,
                ))
        return out


# --------------------------------------------------------------------------- #
def _motion(action, t0: float, t1: float) -> float | None:
    if action is None:
        return None
    sel = (action.timestamps >= t0) & (action.timestamps <= t1)
    vals = action.values[sel]
    if len(vals) < 2:
        return None
    vals = vals[np.isfinite(vals).all(axis=1)]
    if len(vals) < 2:
        return None
    return float(np.abs(vals - vals[0]).max())


@register
class FrozenStreamCheck(Check):
    id = "frozen_stream"
    title = "Frozen stream"

    def run_episode(self, ep: Episode, cfg: dict) -> list[Finding]:
        out: list[Finding] = []
        limit = float(cfg.get("max_frozen_seconds", 1.0))
        min_motion = float(cfg.get("min_action_motion", 1e-3))
        actions = ep.by_role(Role.ACTION)
        action = actions[0] if actions else None

        for stream in ep.streams.values():
            if stream.role == Role.CAMERA and stream.frame_loader is not None:
                try:
                    frames = list(stream.frame_loader())
                except VideoDecodeError:
                    continue  # reported by video_alignment
                if len(frames) < 2:
                    continue
                times = np.array([t for t, _ in frames])
                tol = float(cfg.get("pixel_tolerance", 0.5))
                same = np.array([
                    a == b if isinstance(a, bytes) else float(np.abs(a - b).mean()) < tol
                    for (_, a), (_, b) in zip(frames[:-1], frames[1:])
                ])
            elif stream.role == Role.STATE and stream.values is not None and len(stream) > 1:
                times = stream.timestamps
                tol = float(cfg.get("state_tolerance", 1e-6))
                with np.errstate(invalid="ignore"):
                    same = np.nanmax(np.abs(np.diff(stream.values, axis=0)), axis=1) <= tol
            else:
                continue

            for start, end in runs_of_true(same):
                t0, t1 = times[start], times[end]  # run of equal steps spans frames start..end
                if t1 - t0 < limit:
                    continue
                moved = _motion(action, t0, t1)
                if moved is not None and moved < min_motion:
                    continue  # robot was holding still on purpose
                why = "" if moved is None else " while the commanded action kept changing"
                out.append(self.finding(
                    f"{stream.name} stopped changing for {t1 - t0:.2f} s{why}.",
                    episode=ep.index, t_start=t0, t_end=t1, stream=stream.name,
                ))
        return out


# --------------------------------------------------------------------------- #
@register
class VideoAlignmentCheck(Check):
    id = "video_alignment"
    title = "Video and data alignment"

    def run_episode(self, ep: Episode, cfg: dict) -> list[Finding]:
        out: list[Finding] = []
        tol = int(cfg.get("max_frame_mismatch", 1))
        rows = ep.meta.get("episode_row")
        for stream in ep.by_role(Role.CAMERA):
            if stream.frame_loader is None:
                continue
            try:
                decoded = sum(1 for _ in stream.frame_loader())
            except VideoDecodeError as exc:
                out.append(self.finding(f"Video failed to decode: {exc}", episode=ep.index, stream=stream.name))
                continue
            if rows is None:
                continue  # MCAP cameras have no frame count to compare against
            expected = len(stream.timestamps)
            declared = stream.declared_frames
            if abs(decoded - expected) > tol:
                t_cut = decoded / ep.fps if ep.fps else None
                gap = expected - decoded
                what = f"{gap} frames short" if gap > 0 else f"{-gap} frames too long"
                note = "" if declared is None or abs(declared - decoded) <= tol else f"; its metadata claims {declared}"
                out.append(self.finding(
                    f"{stream.name} has {decoded} frames for {expected} data rows ({what}{note}).",
                    episode=ep.index, t_start=t_cut, stream=stream.name,
                ))
            elif declared is not None and abs(declared - expected) > tol:
                out.append(self.finding(
                    f"Video metadata spans {declared} frames, but the episode has {expected} data rows.",
                    episode=ep.index, stream=stream.name,
                ))
        return out


# --------------------------------------------------------------------------- #
@register
class ShortEpisodeCheck(Check):
    id = "short_episode"
    title = "Short or truncated episodes"
    default_severity = Severity.WARNING

    def run_episode(self, ep: Episode, cfg: dict) -> list[Finding]:
        frames = ep.length if ep.length is not None else max((len(s) for s in ep.streams.values()), default=0)
        if frames == 0:
            return [self.finding("Episode has no frames.", episode=ep.index, severity=Severity.ERROR)]
        seconds = frames / ep.fps if ep.fps else ep.duration
        min_s = float(cfg.get("min_seconds", 1.0))
        if seconds < min_s:
            return [self.finding(f"Episode lasts {seconds:.2f} s, under the {min_s:g} s minimum.", episode=ep.index)]
        return []
