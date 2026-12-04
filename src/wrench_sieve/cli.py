"""Command line: ``sieve check`` and ``sieve push``.

Exit codes: 0 = passed, 1 = findings at or above ``--fail-on``, 2 = Sieve itself failed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .config import Config
from .loaders import LoaderError, load_dataset
from .model import Severity
from .runner import run_checks


def _check(args: argparse.Namespace) -> int:
    path = Path(args.path)
    try:
        config = Config.load(args.config, path if path.is_dir() else None)
        dataset = load_dataset(path, args.format, config)
    except (LoaderError, OSError, ValueError) as exc:
        print(f"sieve: {exc}", file=sys.stderr)
        return 2

    report = run_checks(dataset, config, jobs=args.jobs)
    report_dir = Path(args.report_dir) if args.report_dir else (path if path.is_dir() else path.parent) / ".sieve"
    json_path = report.write_json(report_dir / "report.json")

    if not args.quiet:
        print(report.render_text(color=sys.stdout.isatty()))
        print(f"\nReport: {json_path}")
    return 0 if report.passed(Severity(args.fail_on)) else 1


def _push(args: argparse.Namespace) -> int:
    print("sieve push is not built yet (plan milestone 5).", file=sys.stderr)
    return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sieve", description="Health checks for robot manipulation datasets.")
    parser.add_argument("--version", action="version", version=f"sieve {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="Check a dataset and write a report.")
    check.add_argument("path", help="LeRobot v3.0 dataset folder, a folder of .mcap files, or one .mcap file")
    check.add_argument("--format", choices=["auto", "lerobot", "mcap"], default="auto")
    check.add_argument("--config", help="sieve.toml (default: sieve.toml inside the dataset, if present)")
    check.add_argument("--report-dir", help="where to write report.json (default: <dataset>/.sieve)")
    check.add_argument("--fail-on", choices=["error", "warning"], default="error")
    check.add_argument("--jobs", type=int, default=None, help="episodes checked in parallel")
    check.add_argument("--quiet", action="store_true")
    check.set_defaults(func=_check)

    push = sub.add_parser("push", help="Check a dataset, then upload it to the Hugging Face Hub if it passes.")
    push.add_argument("path")
    push.add_argument("--repo", required=True)
    push.add_argument("--policy", choices=["block", "exclude", "warn"], default="block")
    push.set_defaults(func=_push)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
