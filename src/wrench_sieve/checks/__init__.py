from .base import REGISTRY, Check, CheckSkipped, register
from . import core  # noqa: F401  (registers the core checks)
from . import robot  # noqa: F401  (registers the robot checks)

__all__ = ["REGISTRY", "Check", "CheckSkipped", "register"]
