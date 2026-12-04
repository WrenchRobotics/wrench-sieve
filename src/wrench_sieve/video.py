"""Video decoding for checks.

Checks compare frames, not pixels for their own sake, so each decoded frame is
reduced to a small grayscale "signature" (at most 64x64). That keeps memory flat
and lets one decode serve every check that needs the camera stream.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterator

import av
import numpy as np

SIGNATURE_SIZE = 64


class VideoDecodeError(Exception):
    pass


def frame_signature(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    sy, sx = max(1, h // SIGNATURE_SIZE), max(1, w // SIGNATURE_SIZE)
    h2, w2 = (h // sy) * sy, (w // sx) * sx
    g = gray[:h2, :w2].astype(np.float32)
    return g.reshape(h2 // sy, sy, w2 // sx, sx).mean(axis=(1, 3))


def video_segment_loader(
    path: Path, t0: float, t1: float, fps: float | None
) -> Callable[[], Iterator[tuple[float, np.ndarray]]]:
    """Return a callable yielding (t - t0, signature) for frames in [t0, t1).

    LeRobot v3.0 stores many episodes back to back in one file, so frames are
    selected by presentation time. Results are memoised: the first check to ask
    pays for the decode, later checks reuse it.
    """
    cache: list[tuple[float, np.ndarray]] | None = None
    half = 0.5 / fps if fps else 1e-3

    def load() -> Iterator[tuple[float, np.ndarray]]:
        nonlocal cache
        if cache is None:
            frames: list[tuple[float, np.ndarray]] = []
            try:
                with av.open(str(path)) as container:
                    stream = container.streams.video[0]
                    if t0 > 0 and stream.time_base:
                        container.seek(int(max(0.0, t0 - 1.0) / stream.time_base), stream=stream)
                    for frame in container.decode(stream):
                        t = frame.time
                        if t is None:
                            continue
                        if t < t0 - half:
                            continue
                        if t >= t1 - half:
                            break
                        frames.append((t - t0, frame_signature(frame.to_ndarray(format="gray"))))
            except (av.FFmpegError, OSError) as exc:
                raise VideoDecodeError(f"{path.name}: {exc}") from exc
            cache = frames
        return iter(cache)

    return load
