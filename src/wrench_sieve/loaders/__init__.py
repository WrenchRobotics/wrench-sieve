"""Loaders turn a dataset on disk into the shared ``Dataset`` model."""

from __future__ import annotations

from pathlib import Path

from ..config import Config
from ..model import Dataset


class LoaderError(Exception):
    """The input could not be read as any supported format."""


def detect_format(path: Path) -> str:
    path = Path(path)
    if (path / "meta" / "info.json").is_file():
        return "lerobot"
    if path.is_file() and path.suffix == ".mcap":
        return "mcap"
    if path.is_dir() and any(path.glob("*.mcap")):
        return "mcap"
    raise LoaderError(
        f"{path} is neither a LeRobot v3.0 dataset (no meta/info.json) nor MCAP recordings (no .mcap files)."
    )


def load_dataset(path: str | Path, fmt: str = "auto", config: Config | None = None) -> Dataset:
    path = Path(path)
    config = config or Config()
    if not path.exists():
        raise LoaderError(f"{path} does not exist.")
    fmt = detect_format(path) if fmt == "auto" else fmt
    if fmt == "lerobot":
        from .lerobot import load_lerobot

        return load_lerobot(path)
    if fmt == "mcap":
        from .mcap import load_mcap

        return load_mcap(path, config)
    raise LoaderError(f"Unknown format {fmt!r}; expected auto, lerobot or mcap.")
