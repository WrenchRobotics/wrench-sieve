"""Configuration: defaults that work on a typical dataset, overridable by sieve.toml.

Example ``sieve.toml``::

    [checks]
    disabled = ["short_episode"]

    [checks.timestamps]
    max_gap_factor = 1.5          # a gap larger than 1.5 frame periods is an error

    [checks.frozen_stream]
    max_frozen_seconds = 1.0

    [mcap]
    state_topic = "/joint_states"
    action_topic = "/action"
    camera_topics = ["/camera/head"]

    [report]
    # Link each finding in report.html to Replay. Placeholders: {dataset},
    # {episode}, {t}, {t_end}, {check}, {stream}. Values are URL-encoded.
    replay_url = "https://replay.example.com/?dataset={dataset}&episode={episode}&t={t}"
    replay_dataset = "my-dataset"   # {dataset}; defaults to the dataset folder name
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

DEFAULTS: dict = {
    "checks": {
        "disabled": [],
        "severity": {},  # per-check override, e.g. {"short_episode": "error"}
        "timestamps": {"max_gap_factor": 1.5},
        "frozen_stream": {
            "max_frozen_seconds": 1.0,
            # Mean absolute pixel difference (0-255 scale) below which two frames
            # count as identical. Compressed video never repeats bit-exactly.
            "pixel_tolerance": 0.5,
            # Numeric state counts as frozen when no joint moves more than this.
            "state_tolerance": 1e-6,
            # Only flag a freeze if the commanded action moved meanwhile.
            "min_action_motion": 1e-3,
        },
        "short_episode": {"min_seconds": 1.0},
        "video_alignment": {"max_frame_mismatch": 1},
    },
    "mcap": {
        "state_topic": "/joint_states",
        "state_field": "position",
        "action_topic": "/action",
        "action_field": "position",
        "camera_topics": [],
        "fps": None,
    },
    "report": {"replay_url": None, "replay_dataset": None},
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


@dataclass
class Config:
    data: dict = field(default_factory=lambda: copy.deepcopy(DEFAULTS))
    path: Path | None = None

    @classmethod
    def load(cls, path: str | Path | None, dataset_root: Path | None = None) -> "Config":
        """Load ``path``, else ``sieve.toml`` inside the dataset, else defaults."""
        candidate = Path(path) if path else None
        if candidate is None and dataset_root is not None:
            local = Path(dataset_root) / "sieve.toml"
            if local.is_file():
                candidate = local
        if candidate is None:
            return cls()
        with open(candidate, "rb") as fh:
            user = tomllib.load(fh)
        return cls(data=_deep_merge(DEFAULTS, user), path=candidate)

    def fingerprint(self) -> str:
        """Hash of the settings that change findings (not report presentation)."""
        relevant = {k: v for k, v in self.data.items() if k != "report"}
        return hashlib.sha256(json.dumps(relevant, sort_keys=True, default=str).encode()).hexdigest()[:16]

    def check(self, check_id: str) -> dict:
        return self.data["checks"].get(check_id, {})

    def enabled(self, check_id: str) -> bool:
        return check_id not in self.data["checks"]["disabled"]

    def severity_override(self, check_id: str) -> str | None:
        return self.data["checks"]["severity"].get(check_id)

    @property
    def mcap(self) -> dict:
        return self.data["mcap"]

    @property
    def report(self) -> dict:
        return self.data["report"]
