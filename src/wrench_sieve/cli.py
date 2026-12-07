"""Command line: ``sieve check`` and ``sieve push``.

Exit codes: 0 = passed, 1 = findings at or above ``--fail-on``, 2 = Sieve itself failed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .config import Config
from .html_report import ReplayTemplateError, validate_replay_url
from .loaders import LoaderError, load_dataset
from .model import Severity
from .runner import run_checks


def _load_config(args: argparse.Namespace, path: Path) -> Config:
    config = Config.load(args.config, path if path.is_dir() else None)
    if args.replay_url:
        config.data["report"]["replay_url"] = args.replay_url
    if args.urdf:
        config.robot["urdf"] = str(Path(args.urdf).resolve())
    if config.report["replay_url"]:
        validate_replay_url(config.report["replay_url"])
    return config


def _report_dir(args: argparse.Namespace, path: Path) -> Path:
    return Path(args.report_dir) if args.report_dir else (path if path.is_dir() else path.parent) / ".sieve"


def _check(args: argparse.Namespace) -> int:
    path = Path(args.path)
    try:
        config = _load_config(args, path)
        dataset = load_dataset(path, args.format, config)
    except (LoaderError, OSError, ValueError) as exc:
        print(f"sieve: {exc}", file=sys.stderr)
        return 2

    report = run_checks(dataset, config, jobs=args.jobs)
    report_dir = _report_dir(args, path)
    json_path = report.write_json(report_dir / "report.json")
    html_path = report.write_html(report_dir / "report.html", config.report["replay_url"], config.report["replay_dataset"])

    if not args.quiet:
        print(report.render_text(color=sys.stdout.isatty()))
        print(f"\nReport: {html_path}\n        {json_path}")
    return 0 if report.passed(Severity(args.fail_on)) else 1


def _push(args: argparse.Namespace) -> int:
    from .upload import PushError, push

    path = Path(args.path)
    color = sys.stdout.isatty()

    def c(code: str, s: str) -> str:
        return f"\033[{code}m{s}\033[0m" if color else s

    try:
        config = _load_config(args, path)
        result = push(
            path,
            args.repo,
            args.policy,
            revision=args.revision,
            private=args.private,
            config=config,
            fmt=args.format,
            fail_on=args.fail_on,
            report_dir=_report_dir(args, path),
            dry_run=args.dry_run,
            jobs=args.jobs,
        )
    except (PushError, LoaderError, OSError, ValueError) as exc:
        print(f"sieve: {exc}", file=sys.stderr)
        return 2

    report = result.report
    if not args.quiet:
        print(report.render_text(color=color))
        reused = "  (reused: dataset unchanged since this report was written)" if result.reused_report else ""
        print(f"\nReport: {_report_dir(args, path) / 'report.html'}{reused}\n")

    if result.blocked_reason:
        print(c("31;1", "✗ Upload blocked: ") + result.blocked_reason + ". Nothing was uploaded.")
        if args.policy == "block" and not report.dataset_level(Severity(args.fail_on)):
            clean = len(report.episodes) - len(report.failing_episodes(Severity(args.fail_on)))
            if clean:
                print(f"  To upload only the {clean} clean episodes, rerun with --policy exclude.")
        return 1

    if result.excluded:
        print(
            c("33", "! ")
            + f"Excluded {len(result.excluded)} episode{'s' * (len(result.excluded) != 1)}: "
            + ", ".join(map(str, result.excluded))
            + f"; the other {result.episodes_uploaded} were renumbered from 0."
        )
    elif args.policy == "warn" and not report.passed(Severity(args.fail_on)):
        print(c("33", "! ") + f"Uploading {len(report.failing_episodes(Severity(args.fail_on)))} episodes with findings (policy: warn).")
    for note in result.notes:
        print(c("2", f"  {note}"))

    if args.dry_run:
        files = [p for p in result.staging.rglob("*") if p.is_file()]
        size = sum(p.stat().st_size for p in files) / 1e6
        print(
            f"Dry run: would upload {result.episodes_uploaded} episodes ({len(files)} files, {size:.1f} MB) "
            f"to {args.repo}.\n  Staged in {result.staging}"
        )
        return 0

    print(c("32;1", "✓ Uploaded ") + f"{result.episodes_uploaded} episodes to {result.url}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sieve", description="Health checks for robot manipulation datasets.")
    parser.add_argument("--version", action="version", version=f"sieve {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="Check a dataset and write a report.")
    check.add_argument("path", help="LeRobot v3.0 dataset folder, a folder of .mcap files, or one .mcap file")
    check.add_argument("--format", choices=["auto", "lerobot", "mcap"], default="auto")
    check.add_argument("--config", help="sieve.toml (default: sieve.toml inside the dataset, if present)")
    check.add_argument("--urdf", help="robot URDF, for joint limits; overrides [robot] urdf")
    check.add_argument("--report-dir", help="where to write report.json (default: <dataset>/.sieve)")
    check.add_argument("--fail-on", choices=["error", "warning"], default="error")
    check.add_argument("--jobs", type=int, default=None, help="episodes checked in parallel")
    check.add_argument("--replay-url", help="link findings to Replay; overrides [report] replay_url")
    check.add_argument("--quiet", action="store_true")
    check.set_defaults(func=_check)

    push = sub.add_parser("push", help="Check a dataset, then upload it to the Hugging Face Hub if it passes.")
    push.add_argument("path", help="LeRobot v3.0 dataset folder, a folder of .mcap files, or one .mcap file")
    push.add_argument("--repo", required=True, help="Hugging Face dataset repo, ORG/NAME")
    push.add_argument(
        "--policy",
        choices=["block", "exclude", "warn"],
        default="block",
        help="block: stop on findings (default); exclude: upload a copy without flagged episodes; "
        "warn: upload everything",
    )
    push.add_argument("--revision", help="branch to upload to (created if missing; default: main)")
    push.add_argument("--private", action="store_true", help="create the repo as private (only applies to a new repo)")
    push.add_argument("--config", help="sieve.toml (default: sieve.toml inside the dataset, if present)")
    push.add_argument("--format", choices=["auto", "lerobot", "mcap"], default="auto")
    push.add_argument("--urdf", help="robot URDF, for joint limits; overrides [robot] urdf")
    push.add_argument("--fail-on", choices=["error", "warning"], default="error")
    push.add_argument("--report-dir", help="where reports and the upload staging folder go (default: <dataset>/.sieve)")
    push.add_argument("--replay-url", help="link findings in report.html to Replay")
    push.add_argument("--jobs", type=int, default=None)
    push.add_argument("--dry-run", action="store_true", help="check and stage the upload, but do not upload")
    push.add_argument("--quiet", action="store_true")
    push.set_defaults(func=_push)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
