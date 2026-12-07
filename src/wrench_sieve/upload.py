"""``sieve push``: check a dataset, apply a policy, and upload only what passes.

Policies:

* ``block`` (default): any finding at or above ``fail_on`` stops the upload.
* ``exclude``: episodes with such findings are left out of a re-indexed copy,
  which is uploaded. Dataset-level findings still block, since dropping
  episodes cannot fix them.
* ``warn``: everything is uploaded, findings and all.

Every upload also carries ``sieve_report.json`` and a health section in the
dataset card (``README.md``). The upload uses the person's own Hugging Face
login (``hf auth login`` or ``HF_TOKEN``); Sieve never stores the token.

Use from Python, e.g. at the end of a recording script::

    from wrench_sieve import push
    result = push("./dataset", "my-org/pick-cube", policy="exclude")
"""

from __future__ import annotations

import datetime as dt
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import __version__
from .config import Config
from .loaders import load_dataset
from .model import Severity
from .report import Report, fingerprint
from .runner import run_checks
from .subset import Subset, stage

POLICIES = ("block", "exclude", "warn")
PROJECT_URL = "https://github.com/WrenchRobotics/wrench-sieve"
CARD_START = "<!-- sieve-health:start -->"
CARD_END = "<!-- sieve-health:end -->"


class PushError(Exception):
    """Sieve could not finish the push (bad arguments, no login, Hub error)."""


@dataclass
class PushResult:
    report: Report
    policy: str
    uploaded: bool
    blocked_reason: str | None = None
    reused_report: bool = False
    excluded: list[int] = field(default_factory=list)
    episode_map: dict[int, int] = field(default_factory=dict)
    staging: Path | None = None
    url: str | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def episodes_uploaded(self) -> int:
        return len(self.episode_map)


def default_report_dir(path: Path) -> Path:
    path = Path(path)
    return (path if path.is_dir() else path.parent) / ".sieve"


def load_or_run(
    path: Path, config: Config, fmt: str = "auto", report_dir: Path | None = None, jobs: int | None = None
) -> tuple[Report, bool]:
    """Reuse ``report.json`` if it covers these exact files and settings, else check again."""
    report_path = Path(report_dir or default_report_dir(path)) / "report.json"
    if report_path.is_file():
        try:
            old = Report.read_json(report_path)
        except (ValueError, KeyError):
            old = None
        if (
            old is not None
            and old.sieve_version == __version__
            and old.config_hash == config.fingerprint()
            and old.fingerprint == fingerprint(path)
        ):
            return old, True
    dataset = load_dataset(path, fmt, config)
    return run_checks(dataset, config, jobs=jobs), False


def _decide(report: Report, policy: str, fail_on: Severity) -> tuple[set[int], str | None]:
    """Return (episodes to exclude, reason the upload is blocked or None)."""
    failing = report.failing_episodes(fail_on)
    level = "errors" if fail_on == Severity.ERROR else "errors or warnings"
    if policy == "warn" or report.passed(fail_on):
        return set(), None
    if policy == "block":
        parts = []
        if failing:
            parts.append(f"{len(failing)} of {len(report.episodes)} episodes have {level}")
        if report.dataset_level(fail_on):
            parts.append(f"{len(report.dataset_level(fail_on))} dataset-level finding(s)")
        return set(), "; ".join(parts) + " (policy: block)"
    # exclude
    if report.dataset_level(fail_on):
        return set(), (
            f"{len(report.dataset_level(fail_on))} dataset-level finding(s) cannot be fixed by excluding episodes"
        )
    if len(failing) == len(report.episodes):
        return set(), f"every episode has {level}; nothing would be left to upload"
    return set(failing), None


def push(
    path: str | Path,
    repo: str,
    policy: str = "block",
    *,
    revision: str | None = None,
    private: bool = False,
    config: Config | str | Path | None = None,
    fmt: str = "auto",
    fail_on: Severity | str = Severity.ERROR,
    report_dir: str | Path | None = None,
    token: str | None = None,
    dry_run: bool = False,
    jobs: int | None = None,
    api=None,
) -> PushResult:
    """Check ``path`` and upload it to the dataset repo ``repo`` if ``policy`` allows.

    Returns a ``PushResult``; ``result.uploaded`` is False when the upload was
    blocked (see ``result.blocked_reason``) or ``dry_run`` is set. Raises
    ``PushError`` when Sieve itself cannot finish.
    """
    path = Path(path)
    if policy not in POLICIES:
        raise PushError(f"Unknown policy {policy!r}; expected one of {', '.join(POLICIES)}.")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        raise PushError(f"--repo must look like ORG/NAME, got {repo!r}.")
    if not path.exists():
        raise PushError(f"{path} does not exist.")
    fail_on = Severity(fail_on)
    if not isinstance(config, Config):
        config = Config.load(config, path if path.is_dir() else None)
    report_dir = Path(report_dir) if report_dir else default_report_dir(path)

    report, reused = load_or_run(path, config, fmt, report_dir, jobs)
    if not reused:
        report.write_json(report_dir / "report.json")
        report.write_html(report_dir / "report.html", config.report["replay_url"], config.report["replay_dataset"])

    exclude, blocked = _decide(report, policy, fail_on)
    result = PushResult(report=report, policy=policy, uploaded=False, blocked_reason=blocked, reused_report=reused)
    if blocked:
        return result

    subset = stage(path, report_dir / "upload", report.format, report.episodes, exclude)
    result.staging, result.excluded, result.episode_map = subset.root, subset.excluded, subset.episode_map
    result.notes += subset.notes
    if subset.excluded:
        _verify_subset(subset, report.format, config)

    if dry_run:
        _write_extras(subset, report, policy, repo, existing_card=None)
        return result

    api = api or _hub_api(token)
    try:
        api.whoami()
    except Exception as exc:
        raise PushError(
            "Not logged in to Hugging Face. Run `hf auth login` or set HF_TOKEN, then try again."
            f" ({type(exc).__name__}: {exc})"
        ) from exc

    try:
        api.create_repo(repo, repo_type="dataset", private=private, exist_ok=True)
        if revision:
            api.create_branch(repo, branch=revision, repo_type="dataset", exist_ok=True)
        existing_card = None
        if not (subset.root / "README.md").exists():
            existing_card = _remote_card(api, repo, revision)
        _write_extras(subset, report, policy, repo, existing_card)

        # A LeRobot dataset is a snapshot: files left over from an earlier push
        # (e.g. a data file whose episodes are now excluded) would corrupt it.
        delete = ["data/*", "meta/*", "videos/*"] if report.format == "lerobot" else None
        excluded = f", {len(subset.excluded)} excluded" if subset.excluded else ""
        commit = api.upload_folder(
            repo_id=repo,
            folder_path=str(subset.root),
            repo_type="dataset",
            revision=revision,
            commit_message=f"Upload {len(subset.episode_map)} episodes checked by Sieve{excluded}",
            delete_patterns=delete,
        )
        if report.format == "lerobot":
            _tag_codebase_version(api, repo, revision, subset.root)
    except PushError:
        raise
    except Exception as exc:
        raise PushError(f"Upload to {repo} failed: {type(exc).__name__}: {exc}") from exc

    result.uploaded = True
    result.url = getattr(commit, "repo_url", None) or f"https://huggingface.co/datasets/{repo}"
    result.url = str(result.url)
    return result


# --------------------------------------------------------------------------- helpers
def _hub_api(token: str | None):
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise PushError('sieve push needs huggingface_hub: pip install "wrench_sieve[push]"') from exc
    return HfApi(token=token)


def _verify_subset(subset: Subset, fmt: str, config: Config) -> None:
    """Re-run the schema check on the re-indexed copy before anything is uploaded."""
    from .checks import REGISTRY

    only_schema = Config(data={**config.data, "checks": {**config.data["checks"], "disabled": [c for c in REGISTRY if c != "schema"]}})
    report = run_checks(load_dataset(subset.root, fmt, only_schema), only_schema)
    if not report.passed():
        details = "; ".join(f.message for f in report.findings[:3])
        raise PushError(f"The re-indexed copy in {subset.root} failed the schema check: {details}")


def _remote_card(api, repo: str, revision: str | None) -> str | None:
    try:
        if not api.file_exists(repo, "README.md", repo_type="dataset", revision=revision):
            return None
        local = api.hf_hub_download(repo, "README.md", repo_type="dataset", revision=revision)
        return Path(local).read_text(encoding="utf-8")
    except Exception:
        return None  # a fresh repo or a missing branch: write a new card


def _tag_codebase_version(api, repo: str, revision: str | None, root: Path) -> None:
    """LeRobot loads the revision tagged with the dataset's codebase version, so move that tag here."""
    version = json.loads((root / "meta" / "info.json").read_text()).get("codebase_version")
    if not version:
        return
    try:
        api.delete_tag(repo, tag=version, repo_type="dataset")
    except Exception:
        pass  # no such tag yet
    api.create_tag(repo, tag=version, revision=revision, repo_type="dataset", exist_ok=True)


def _write_extras(subset: Subset, report: Report, policy: str, repo: str, existing_card: str | None) -> None:
    """Add ``sieve_report.json`` and the dataset card to the staged folder."""
    data = report.to_dict()
    data["upload"] = {
        "repo": repo,
        "policy": policy,
        "excluded_episodes": subset.excluded,
        "episode_map": {str(k): v for k, v in subset.episode_map.items()},
        "note": "Episode numbers in findings refer to the dataset as checked; episode_map gives their number in this repo.",
    }
    (subset.root / "sieve_report.json").write_text(json.dumps(data, indent=2) + "\n")

    card_path = subset.root / "README.md"
    if card_path.is_symlink() or card_path.exists():
        base = card_path.read_text(encoding="utf-8")
        card_path.unlink()  # never write through a link into the user's dataset
    elif existing_card is not None:
        base = existing_card
    else:
        base = _new_card(repo, report.format)
    card_path.write_text(splice_health_section(base, health_section(report, subset, policy)), encoding="utf-8")


def _new_card(repo: str, fmt: str) -> str:
    front = ["---", "task_categories:", "- robotics", "tags:", "- sieve"]
    if fmt == "lerobot":
        front += ["- LeRobot", "configs:", "- config_name: default", "  data_files: data/*/*.parquet"]
    front.append("---")
    name = repo.split("/", 1)[1]
    return "\n".join(front) + f"\n\n# {name}\n"


def health_section(report: Report, subset: Subset, policy: str) -> str:
    date = (report.created_at or dt.date.today().isoformat())[:10]
    failing = report.failing_episodes()
    warned = sorted(set(report.failing_episodes(Severity.WARNING)) - set(failing))
    checked = len(report.episodes)
    uploaded = len(subset.episode_map)

    def eps(xs: list[int]) -> str:
        shown = ", ".join(str(x) for x in xs[:20])
        return f"{len(xs)} ({shown}{', …' if len(xs) > 20 else ''})" if xs else "0"

    rows = [
        ("Episodes checked", str(checked)),
        ("Episodes passed", str(checked - len(failing) - len(warned))),
    ]
    if warned:
        rows.append(("Episodes with warnings only", eps(warned)))
    if subset.excluded:
        rows.append(("Episodes excluded", eps(subset.excluded)))
    elif failing:
        rows.append(("Episodes with errors (uploaded)", eps(failing)))
    rows += [
        ("Episodes in this repo", str(uploaded)),
        ("Upload policy", f"`{policy}`"),
        ("Checks run", ", ".join(f"`{c}`" for c in report.checks)),
    ]
    if report.skipped:
        rows.append(("Checks skipped", ", ".join(f"`{c}` ({why.split(' (')[0]})" for c, why in report.skipped.items())))
    lines = [
        CARD_START,
        "## Dataset health",
        "",
        f"Checked by [Sieve]({PROJECT_URL}) {report.sieve_version} on {date}. "
        "Every finding is listed in [`sieve_report.json`](sieve_report.json).",
        "",
        "| | |",
        "| --- | --- |",
        *(f"| {k} | {v} |" for k, v in rows),
    ]
    if subset.excluded:
        lines += [
            "",
            "Excluded episodes are numbered as in the dataset that was checked. "
            "The remaining episodes were renumbered from 0; `sieve_report.json` maps old numbers to new.",
        ]
    lines.append(CARD_END)
    return "\n".join(lines)


def splice_health_section(card: str, section: str) -> str:
    """Replace an earlier health section, or append one."""
    pattern = re.compile(re.escape(CARD_START) + r".*?" + re.escape(CARD_END), re.S)
    if pattern.search(card):
        return pattern.sub(lambda _: section, card, count=1)
    return card.rstrip("\n") + "\n\n" + section + "\n"
