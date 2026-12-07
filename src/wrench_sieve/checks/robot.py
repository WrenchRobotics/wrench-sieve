"""Robot checks: joint limits, action spikes and embodiment drift.

Unlike the core checks, these need to know something about the robot. Joint
limits come from a URDF or from ``sieve.toml``; without either, that check is
skipped and the report says so. Action spikes and embodiment drift work from the
data alone, using thresholds that can be tuned per dataset.
"""

from __future__ import annotations

import threading
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..model import Dataset, Episode, Finding, Role, Severity, Stream, runs_of_true
from .base import Check, CheckSkipped, register
from .core import MAX_FINDINGS_PER_STREAM, _fmt_t

# Suffixes datasets add to joint names that URDFs don't use, e.g. "shoulder_pan.pos".
_NAME_SUFFIXES = (".pos", "_pos", ".position", "_position")


def normalize_joint_name(name: str) -> str:
    name = name.strip().lower()
    for suffix in _NAME_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def read_urdf_limits(path: str | Path, joint_units: str = "rad") -> dict[str, tuple[float, float]]:
    """Lower and upper limits of every revolute and prismatic joint in a URDF.

    Continuous and fixed joints have no limits and are left out. With
    ``joint_units = "deg"``, revolute limits are converted from radians.
    """
    limits: dict[str, tuple[float, float]] = {}
    for joint in ET.parse(path).getroot().iter("joint"):
        kind, name, limit = joint.get("type"), joint.get("name"), joint.find("limit")
        if kind not in ("revolute", "prismatic") or not name or limit is None:
            continue
        if limit.get("lower") is None or limit.get("upper") is None:
            continue
        lo, hi = float(limit.get("lower")), float(limit.get("upper"))
        if kind == "revolute" and joint_units == "deg":
            lo, hi = np.degrees(lo), np.degrees(hi)
        limits[name] = (float(lo), float(hi))
    return limits


def _numeric(ep: Episode, *roles: Role) -> list[Stream]:
    return [s for s in ep.streams.values() if s.role in roles and s.values is not None and len(s)]


def _more(check: Check, ep: Episode, stream: Stream, extra: int, what: str) -> list[Finding]:
    if extra <= 0:
        return []
    return [check.finding(f"{extra} more {what} in {stream.name}.", episode=ep.index, stream=stream.name)]


# --------------------------------------------------------------------------- #
@register
class JointLimitCheck(Check):
    id = "joint_limits"
    title = "Joint limits"

    def __init__(self, severity: Severity | None = None):
        super().__init__(severity)
        self.limits: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()
        self._matched = False
        self._urdf_failed = False
        self._names_seen: set[str] = set()

    def run_dataset(self, dataset: Dataset, cfg: dict) -> list[Finding]:
        robot = cfg.get("robot", {})
        urdf = robot.get("urdf")
        if urdf:
            try:
                self.limits.update(read_urdf_limits(urdf, robot.get("joint_units", "rad")))
            except (OSError, ET.ParseError, ValueError) as exc:
                self._urdf_failed = True
                return [self.finding(f"Could not read URDF {urdf}: {exc}", severity=Severity.ERROR)]
        for name, pair in (cfg.get("limits") or {}).items():
            lo, hi = (float(x) for x in pair)
            self.limits[name] = (lo, hi)
        self.limits = {normalize_joint_name(k): v for k, v in self.limits.items()}
        if not self.limits:
            raise CheckSkipped("no URDF or joint limits given (pass --urdf, or set [robot] urdf in sieve.toml)")
        return []

    def run_episode(self, ep: Episode, cfg: dict) -> list[Finding]:
        tol = float(cfg.get("tolerance", 1e-3))
        out: list[Finding] = []
        for stream in _numeric(ep, Role.STATE, Role.ACTION):
            with self._lock:
                self._names_seen.update(stream.names or [])
            found = 0
            for i in range(stream.width):
                limit = self.limits.get(normalize_joint_name(stream.dim_name(i)))
                if limit is None:
                    continue
                with self._lock:
                    self._matched = True
                lo, hi = limit
                v = stream.values[:, i]
                with np.errstate(invalid="ignore"):
                    above, below = v > hi + tol, v < lo - tol
                for mask, side, bound, pick in ((above, "upper", hi, np.nanmax), (below, "lower", lo, np.nanmin)):
                    for start, end in runs_of_true(mask):
                        found += 1
                        if found > MAX_FINDINGS_PER_STREAM:
                            continue
                        n = end - start
                        out.append(self.finding(
                            f"{stream.dim_name(i)} in {stream.name} reaches {pick(v[start:end]):.3g}, past its "
                            f"{side} limit {bound:.3g}, for {n} frame{'s' * (n != 1)} from {_fmt_t(stream.timestamps[start])}.",
                            episode=ep.index, t_start=stream.timestamps[start], t_end=stream.timestamps[end - 1],
                            stream=stream.name,
                        ))
            out += _more(self, ep, stream, found - MAX_FINDINGS_PER_STREAM, "joint-limit violations")
        return out

    def finish(self, dataset: Dataset, cfg: dict) -> list[Finding]:
        if not self._matched and not self._urdf_failed:
            have = ", ".join(sorted(self.limits)[:4]) + ("…" if len(self.limits) > 4 else "")
            if not self._names_seen:
                raise CheckSkipped(f"the dataset does not name its joints, so limits for {have} cannot be matched")
            seen = ", ".join(sorted(self._names_seen)[:4]) + ("…" if len(self._names_seen) > 4 else "")
            raise CheckSkipped(f"no joint names match the limits (limits for {have}; dataset joints {seen})")
        return []


# --------------------------------------------------------------------------- #
def _step_limits(max_step, stream: Stream) -> np.ndarray | None:
    """Per-dimension step limit from a number or a {joint name: limit} table."""
    if max_step is None:
        return None
    if isinstance(max_step, (int, float)):
        return np.full(stream.width, float(max_step))
    table = {normalize_joint_name(k): float(v) for k, v in max_step.items()}
    limits = np.array([table.get(normalize_joint_name(stream.dim_name(i)), np.inf) for i in range(stream.width)])
    return None if np.isinf(limits).all() else limits


@register
class ActionSpikeCheck(Check):
    """Flags commanded actions that jump away for a frame or two and come back.

    A median filter over ``2 * max_spike_frames + 1`` frames removes such a
    spike but keeps a lasting step (a gripper closing) intact, so the difference
    between the action and its filtered copy isolates the spikes.
    """

    id = "action_spikes"
    title = "Action spikes"

    def run_episode(self, ep: Episode, cfg: dict) -> list[Finding]:
        half = max(1, int(cfg.get("max_spike_frames", 2)))
        factor = float(cfg.get("spike_factor", 10.0))
        fraction = float(cfg.get("range_fraction", 0.5))
        floor = float(cfg.get("min_jump", 0.05))
        out: list[Finding] = []

        for stream in _numeric(ep, Role.ACTION):
            v, ts = stream.values, stream.timestamps
            if len(v) < 2 * half + 1:
                continue
            padded = np.pad(v, ((half, half), (0, 0)), mode="edge")
            with np.errstate(invalid="ignore"):
                resid = v - np.median(sliding_window_view(padded, 2 * half + 1, axis=0), axis=-1)
            found = 0
            spike_frames: set[tuple[int, int]] = set()
            for i in range(stream.width):
                r, col = resid[:, i], v[:, i]
                ok = np.isfinite(r)
                if ok.sum() < 2 * half + 1:
                    continue
                noise = 1.4826 * float(np.median(np.abs(r[ok] - np.median(r[ok]))))
                p5, p95 = np.percentile(col[np.isfinite(col)], [5, 95])
                threshold = max(factor * noise, fraction * float(p95 - p5), floor)
                with np.errstate(invalid="ignore"):
                    mask = np.abs(r) > threshold
                for start, end in runs_of_true(mask):
                    spike_frames.update((i, k) for k in range(start - 1, end + 1))
                    found += 1
                    if found > MAX_FINDINGS_PER_STREAM:
                        continue
                    peak = start + int(np.nanargmax(np.abs(r[start:end])))
                    n = end - start
                    out.append(self.finding(
                        f"{stream.dim_name(i)} in {stream.name} jumps {abs(r[peak]):.3g} away from its neighbours "
                        f"for {n} frame{'s' * (n != 1)} at {_fmt_t(ts[start])} (threshold {threshold:.3g}).",
                        episode=ep.index, t_start=ts[start], t_end=ts[end - 1], stream=stream.name,
                    ))

            limits = _step_limits(cfg.get("max_step"), stream)
            if limits is not None:
                with np.errstate(invalid="ignore"):
                    steps = np.abs(np.diff(v, axis=0))
                for i in range(stream.width):
                    for start, end in runs_of_true(steps[:, i] > limits[i]):
                        if (i, start) in spike_frames:
                            continue  # already reported as a spike
                        found += 1
                        if found > MAX_FINDINGS_PER_STREAM:
                            continue
                        out.append(self.finding(
                            f"{stream.dim_name(i)} in {stream.name} changes by {np.nanmax(steps[start:end, i]):.3g} "
                            f"in one step at {_fmt_t(ts[start])} (max_step {limits[i]:g}).",
                            episode=ep.index, t_start=ts[start], t_end=ts[end], stream=stream.name,
                        ))
            out += _more(self, ep, stream, found - MAX_FINDINGS_PER_STREAM, "action spikes")
        return out


# --------------------------------------------------------------------------- #
@register
class EmbodimentDriftCheck(Check):
    """Flags episodes whose streams, joint layout or frame rate differ from the rest.

    Every episode is compared with the most common value among the others, so
    drift shows up on the odd episodes out. LeRobot declares the robot type once
    per dataset, so it cannot differ between episodes there; drift in a merged
    LeRobot dataset shows up as differing feature widths or frame rates.
    """

    id = "embodiment_drift"
    title = "Embodiment drift"

    def __init__(self, severity: Severity | None = None):
        super().__init__(severity)
        self._lock = threading.Lock()
        self._episodes: dict[int, dict] = {}

    def run_episode(self, ep: Episode, cfg: dict) -> list[Finding]:
        numeric = {s.name: s for s in ep.streams.values() if s.values is not None}
        signature = {
            "fps": ep.fps,
            "streams": frozenset(ep.streams),
            "width": {name: s.width for name, s in numeric.items()},
            "names": {name: tuple(s.names) for name, s in numeric.items() if s.names},
        }
        with self._lock:
            self._episodes[ep.index] = signature
        return []

    def finish(self, dataset: Dataset, cfg: dict) -> list[Finding]:
        eps = dict(sorted(self._episodes.items()))
        if len(eps) < 2:
            return []
        out: list[Finding] = []
        n = len(eps)

        usual_streams, count = Counter(s["streams"] for s in eps.values()).most_common(1)[0]
        for idx, sig in eps.items():
            missing, extra = sorted(usual_streams - sig["streams"]), sorted(sig["streams"] - usual_streams)
            if missing:
                out.append(self.finding(
                    f"Lacks {', '.join(missing)}, which {count} of {n} episodes have.", episode=idx
                ))
            for name in extra:
                others = sum(1 for s in eps.values() if name in s["streams"])
                out.append(self.finding(
                    f"Has {name}, which only {others} of {n} episodes have.", episode=idx, stream=name
                ))

        for stream in sorted({name for s in eps.values() for name in s["width"]}):
            have = {i: s for i, s in eps.items() if stream in s["width"]}
            usual_width, count = Counter(s["width"][stream] for s in have.values()).most_common(1)[0]
            for idx, sig in have.items():
                if sig["width"][stream] != usual_width:
                    out.append(self.finding(
                        f"{stream} has {sig['width'][stream]} dimensions; {count} of {len(have)} episodes have {usual_width}.",
                        episode=idx, stream=stream,
                    ))
            named = {i: s["names"][stream] for i, s in have.items() if stream in s["names"] and s["width"][stream] == usual_width}
            if len(named) < 2:
                continue
            usual_names, count = Counter(named.values()).most_common(1)[0]
            for idx, names in named.items():
                if names != usual_names:
                    pos = next(k for k, (a, b) in enumerate(zip(names, usual_names)) if a != b)
                    out.append(self.finding(
                        f"{stream} names dimension {pos} {names[pos]!r}; {count} of {len(named)} episodes call it "
                        f"{usual_names[pos]!r}.",
                        episode=idx, stream=stream,
                    ))

        rates = {i: s["fps"] for i, s in eps.items() if s["fps"]}
        if len(rates) >= 2:
            usual_fps = float(np.median(list(rates.values())))
            tol = float(cfg.get("fps_tolerance", 0.02))
            for idx, fps in rates.items():
                if abs(fps - usual_fps) > tol * usual_fps:
                    out.append(self.finding(
                        f"Runs at {fps:.3g} fps; the other episodes run at about {usual_fps:.3g} fps.", episode=idx
                    ))
        return out
