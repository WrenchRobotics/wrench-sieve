"""Run every enabled check over a dataset and collect a ``Report``."""

from __future__ import annotations

import os
import traceback
from concurrent.futures import ThreadPoolExecutor

from .checks import REGISTRY, Check, CheckSkipped
from .config import Config
from .model import Dataset, Episode, Finding, Severity
from .report import Report


def build_checks(config: Config) -> list[Check]:
    checks = []
    for check_id, cls in REGISTRY.items():
        if not config.enabled(check_id):
            continue
        override = config.severity_override(check_id)
        checks.append(cls(Severity(override) if override else None))
    return checks


def _crash(check: Check, exc: BaseException, episode: int | None = None) -> Finding:
    detail = "".join(traceback.format_exception_only(type(exc), exc)).strip()
    return Finding(
        check=check.id,
        severity=Severity.ERROR,
        message=f"Check crashed and could not finish: {detail}",
        episode=episode,
    )


def run_checks(dataset: Dataset, config: Config, jobs: int | None = None) -> Report:
    """Run ``run_dataset`` for every check, then each episode in parallel, then ``finish``."""
    checks = build_checks(config)
    findings: list[Finding] = []
    skipped: dict[str, str] = {}

    for check in checks:
        try:
            findings += check.run_dataset(dataset, config.check(check.id))
        except CheckSkipped as exc:
            skipped[check.id] = str(exc)
        except Exception as exc:  # a broken check must not hide the others
            findings.append(_crash(check, exc))
    checks = [c for c in checks if c.id not in skipped]

    def check_episode(idx: int) -> list[Finding]:
        try:
            episode: Episode = dataset.load_episode(idx)
        except Exception as exc:
            return [Finding("schema", Severity.ERROR, f"Episode could not be loaded: {exc}", episode=idx)]
        out: list[Finding] = []
        for check in checks:
            try:
                out += check.run_episode(episode, config.check(check.id))
            except Exception as exc:
                out.append(_crash(check, exc, idx))
        return out

    jobs = jobs or min(8, os.cpu_count() or 1)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for result in pool.map(check_episode, dataset.episode_ids):
            findings += result

    for check in checks:
        try:
            findings += check.finish(dataset, config.check(check.id))
        except CheckSkipped as exc:
            skipped[check.id] = str(exc)
            findings = [f for f in findings if f.check != check.id]
        except Exception as exc:
            findings.append(_crash(check, exc))

    ran = [c.id for c in checks if c.id not in skipped]
    return Report.build(dataset, ran, findings, config_hash=config.fingerprint(), skipped=skipped)
