"""Check base class and registry.

A check is a class with an ``id``, a default severity, and one or both of:

* ``run_episode(episode, cfg)`` - called once per episode, in parallel;
* ``run_dataset(dataset, cfg)`` - called once, for cross-episode properties.

Both return a list of ``Finding``. Decorate a subclass with ``@register`` and
it runs automatically; turn it off with ``[checks] disabled = ["<id>"]``.
"""

from __future__ import annotations

from typing import ClassVar

from ..model import Dataset, Episode, Finding, Severity

REGISTRY: dict[str, type["Check"]] = {}


def register(cls: type["Check"]) -> type["Check"]:
    if cls.id in REGISTRY:
        raise ValueError(f"Duplicate check id {cls.id!r}")
    REGISTRY[cls.id] = cls
    return cls


class Check:
    id: ClassVar[str]
    title: ClassVar[str]
    default_severity: ClassVar[Severity] = Severity.ERROR

    def __init__(self, severity: Severity | None = None):
        self.severity = severity or self.default_severity

    def finding(self, message: str, **kwargs) -> Finding:
        severity = kwargs.pop("severity", self.severity)
        return Finding(check=self.id, severity=severity, message=message, **kwargs)

    def run_episode(self, episode: Episode, cfg: dict) -> list[Finding]:
        return []

    def run_dataset(self, dataset: Dataset, cfg: dict) -> list[Finding]:
        return []
