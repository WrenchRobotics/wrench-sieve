"""Reports: ``report.json`` for tools, ``report.html`` and a terminal summary for people.

``report.json`` is the contract other tools read, including ``sieve push``. Its
``fingerprint`` identifies the exact dataset files that were checked and its
``config_hash`` the settings they were checked with, so a report can be reused
only when neither has changed since.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from . import __version__
from .model import Dataset, Finding, Severity

SCHEMA_VERSION = 1
REPORT_FILES = {"report.json", "report.html", "sieve_report.json"}


def fingerprint(root: Path) -> str:
    """Hash file paths, sizes and modification times (not contents: datasets are large)."""
    root = Path(root)
    h = hashlib.sha256()
    paths = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
    for p in paths:
        rel_parts = p.parts if root.is_file() else p.relative_to(root).parts
        # Hidden folders hold Sieve's own output (.sieve/), caches and VCS data.
        if p.name in REPORT_FILES or any(part.startswith(".") for part in rel_parts):
            continue
        st = p.stat()
        rel = p.name if root.is_file() else str(p.relative_to(root))
        h.update(f"{rel}\0{st.st_size}\0{st.st_mtime_ns}\n".encode())
    return h.hexdigest()


@dataclass
class Report:
    dataset: str
    format: str
    robot_type: str | None
    fps: float | None
    episodes: list[int]
    checks: list[str]
    findings: list[Finding]
    created_at: str
    sieve_version: str
    fingerprint: str
    config_hash: str | None = None
    # Checks that could not run on this dataset, with the reason (e.g. no URDF).
    skipped: dict[str, str] = field(default_factory=dict)

    @classmethod
    def build(
        cls,
        ds: Dataset,
        checks: list[str],
        findings: list[Finding],
        config_hash: str | None = None,
        skipped: dict[str, str] | None = None,
    ) -> "Report":
        order = {"error": 0, "warning": 1, "info": 2}
        findings = sorted(
            findings,
            key=lambda f: (f.episode if f.episode is not None else -1, order[f.severity.value], f.check, f.t_start or 0.0),
        )
        return cls(
            dataset=str(ds.root),
            format=ds.format,
            robot_type=ds.robot_type,
            fps=ds.fps,
            episodes=list(ds.episode_ids),
            checks=checks,
            findings=findings,
            created_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            sieve_version=__version__,
            fingerprint=fingerprint(ds.root),
            config_hash=config_hash,
            skipped=dict(skipped or {}),
        )

    # ----------------------------------------------------------------- queries
    def failing_episodes(self, at_least: Severity = Severity.ERROR) -> list[int]:
        return sorted({f.episode for f in self.findings if f.episode is not None and f.severity.rank >= at_least.rank})

    def dataset_level(self, at_least: Severity = Severity.ERROR) -> list[Finding]:
        return [f for f in self.findings if f.episode is None and f.severity.rank >= at_least.rank]

    def count(self, severity: Severity) -> int:
        return sum(1 for f in self.findings if f.severity == severity)

    def passed(self, fail_on: Severity = Severity.ERROR) -> bool:
        return not any(f.severity.rank >= fail_on.rank for f in self.findings)

    # ------------------------------------------------------------------ output
    def to_dict(self) -> dict:
        failing = self.failing_episodes()
        return {
            "schema_version": SCHEMA_VERSION,
            "sieve_version": self.sieve_version,
            "created_at": self.created_at,
            "dataset": self.dataset,
            "format": self.format,
            "robot_type": self.robot_type,
            "fps": self.fps,
            "fingerprint": self.fingerprint,
            "config_hash": self.config_hash,
            "checks": self.checks,
            "skipped": self.skipped,
            "summary": {
                "episodes": len(self.episodes),
                "episodes_with_errors": len(failing),
                "errors": self.count(Severity.ERROR),
                "warnings": self.count(Severity.WARNING),
            },
            "episodes": self.episodes,
            "findings": [f.to_dict() for f in self.findings],
        }

    def write_json(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n")
        return path

    @classmethod
    def read_json(cls, path: Path) -> "Report":
        d = json.loads(Path(path).read_text())
        return cls(
            dataset=d["dataset"],
            format=d["format"],
            robot_type=d.get("robot_type"),
            fps=d.get("fps"),
            episodes=list(d.get("episodes") or range(d["summary"]["episodes"])),
            checks=d["checks"],
            findings=[Finding.from_dict(f) for f in d["findings"]],
            created_at=d["created_at"],
            sieve_version=d["sieve_version"],
            fingerprint=d["fingerprint"],
            config_hash=d.get("config_hash"),
            skipped=d.get("skipped") or {},
        )

    def write_html(self, path: Path, replay_url: str | None = None, replay_dataset: str | None = None) -> Path:
        from .html_report import render_html

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_html(self, replay_url, replay_dataset), encoding="utf-8")
        return path

    def render_text(self, color: bool = False) -> str:
        def c(code: str, s: str) -> str:
            return f"\033[{code}m{s}\033[0m" if color else s

        n = len(self.episodes)
        failing = self.failing_episodes()
        warned = set(self.failing_episodes(Severity.WARNING)) - set(failing)
        clean = n - len(failing) - len(warned)
        fmt = {"lerobot": "LeRobotDataset v3.0", "mcap": "MCAP"}.get(self.format, self.format)
        lines = [
            c("1", f"Sieve {self.sieve_version}") + f"  ·  {fmt}  ·  {n} episodes  ·  {len(self.checks)} checks",
            "",
            f"  {c('32', '✓')} {clean} passed    "
            f"{c('31', '✗')} {len(failing)} with errors    "
            f"{c('33', '!')} {len(warned)} with warnings only",
        ]
        by_check: dict[str, list[Finding]] = defaultdict(list)
        for f in self.findings:
            by_check[f.check].append(f)
        if by_check:
            lines.append("")
        for check in self.checks:
            items = by_check.get(check)
            if not items:
                continue
            errs = sum(1 for f in items if f.severity == Severity.ERROR)
            warns = sum(1 for f in items if f.severity == Severity.WARNING)
            tally = ", ".join(x for x in (f"{errs} error{'s' * (errs != 1)}" if errs else "", f"{warns} warning{'s' * (warns != 1)}" if warns else "") if x)
            lines.append(c("1", f"  {check}") + f"  ({tally})")
            for f in items[:8]:
                where = "dataset" if f.episode is None else f"ep {f.episode}"
                mark = c("31", "✗") if f.severity == Severity.ERROR else c("33", "!")
                lines.append(f"    {mark} {where:>8}  {f.message}")
            if len(items) > 8:
                lines.append(f"      … {len(items) - 8} more in report.json")
        if self.skipped:
            lines.append("")
            for check, reason in self.skipped.items():
                lines.append(c("2", f"  – {check} skipped: {reason}"))
        return "\n".join(lines)
