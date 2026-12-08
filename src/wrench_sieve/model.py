"""The shared data model every loader produces and every check consumes.

Loaders turn a LeRobot v3.0 dataset or a folder of MCAP recordings into a
``Dataset`` of ``Episode`` objects. Each episode holds named ``Stream``s on a
common time base (seconds from the start of the episode), so checks never need
to know which file format the data came from.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import numpy as np


class StreamKind(str, enum.Enum):
    NUMERIC = "numeric"  # state, action, any float vector per timestep
    IMAGE = "image"  # camera frames, loaded lazily


class Role(str, enum.Enum):
    """What a stream means to a policy. Checks use this, not stream names."""

    STATE = "state"
    ACTION = "action"
    CAMERA = "camera"
    OTHER = "other"


@dataclass
class Stream:
    name: str
    kind: StreamKind
    role: Role
    timestamps: np.ndarray  # shape (T,), seconds from episode start
    values: np.ndarray | None = None  # shape (T, D) for numeric streams
    # For image streams: returns an iterator of (timestamp, frame_signature) where
    # the signature is a small array or bytes object used to compare frames.
    # Decoding is deferred because video is the expensive part of a check run.
    frame_loader: Callable[[], Iterator[tuple[float, np.ndarray | bytes]]] | None = None
    # Number of frames the source says it holds, if it can report that cheaply.
    declared_frames: int | None = None
    # One name per column of ``values`` (joint names), when the source gives them.
    names: list[str] | None = None

    def __len__(self) -> int:
        return len(self.timestamps)

    @property
    def width(self) -> int | None:
        return None if self.values is None else int(self.values.shape[1])

    def dim_name(self, i: int) -> str:
        if self.names and i < len(self.names):
            return self.names[i]
        return f"dim {i}"


@dataclass
class Episode:
    index: int
    fps: float | None
    streams: dict[str, Stream]
    source: str  # human-readable pointer to where this episode lives
    length: int | None = None  # frame count declared by metadata, if any
    meta: dict = field(default_factory=dict)

    def by_role(self, role: Role) -> list[Stream]:
        return [s for s in self.streams.values() if s.role == role]

    @property
    def duration(self) -> float:
        ends = [s.timestamps[-1] for s in self.streams.values() if len(s.timestamps)]
        return float(max(ends)) if ends else 0.0


@dataclass
class Dataset:
    root: Path
    format: str  # "lerobot" or "mcap"
    fps: float | None
    robot_type: str | None
    info: dict
    episode_ids: list[int]
    load_episode: Callable[[int], Episode]
    # Problems a loader hit while reading metadata. They become findings of the
    # schema check, so a dataset with broken metadata still gets a full report.
    load_issues: list[str] = field(default_factory=list)
    # Format-specific material for dataset-level checks (e.g. LeRobot's episode table).
    extra: dict = field(default_factory=dict)

    def episodes(self) -> Iterator[Episode]:
        for idx in self.episode_ids:
            yield self.load_episode(idx)


class Severity(str, enum.Enum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"

    @property
    def rank(self) -> int:
        return {"info": 0, "warning": 1, "error": 2}[self.value]


@dataclass
class Finding:
    check: str
    severity: Severity
    message: str
    episode: int | None = None  # None for dataset-level findings
    t_start: float | None = None  # seconds from episode start
    t_end: float | None = None
    stream: str | None = None

    def to_dict(self) -> dict:
        return {
            "check": self.check,
            "severity": self.severity.value,
            "message": self.message,
            "episode": self.episode,
            "t_start": None if self.t_start is None else round(float(self.t_start), 4),
            "t_end": None if self.t_end is None else round(float(self.t_end), 4),
            "stream": self.stream,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Finding":
        return cls(
            check=d["check"],
            severity=Severity(d["severity"]),
            message=d["message"],
            episode=d.get("episode"),
            t_start=d.get("t_start"),
            t_end=d.get("t_end"),
            stream=d.get("stream"),
        )


def runs_of_true(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return [start, end) index pairs for each run of True values in ``mask``."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return []
    padded = np.concatenate([[False], mask, [False]])
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    return list(zip(edges[0::2].tolist(), edges[1::2].tolist()))
