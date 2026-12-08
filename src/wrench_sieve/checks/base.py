"""Check base class and registry.

A check is a class with an ``id``, a default severity, and one or both of:

* ``run_episode(episode, cfg)`` - called once per episode, in parallel;
* ``run_dataset(dataset, cfg)`` - called once, before any episode;
* ``finish(dataset, cfg)`` - called once, after every episode, for checks that
  compare episodes with each other.

All three return a list of ``Finding``. A check that cannot run on this dataset
(for example, joint limits without a URDF) raises ``CheckSkipped`` from
``run_dataset`` or ``finish``; the report lists it as skipped, with the reason. Decorate a subclass with ``@register`` and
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


class CheckSkipped(Exception):
    """Raised by a check that has nothing to work with on this dataset."""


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

    def finish(self, dataset: Dataset, cfg: dict) -> list[Finding]:
        return []
