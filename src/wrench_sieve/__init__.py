"""Sieve: health checks for robot manipulation datasets, by Wrench Robotics."""

__version__ = "0.1.0.dev0"

__all__ = ["__version__", "push", "PushResult", "PushError"]


def __getattr__(name: str):
    # Imported lazily so ``import wrench_sieve`` stays cheap.
    if name in ("push", "PushResult", "PushError"):
        from . import upload as _upload

        return getattr(_upload, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
