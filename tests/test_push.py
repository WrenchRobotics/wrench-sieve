"""Milestone 5: sieve push. The Hub is replaced by a fake that records what would be sent."""

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wrench_sieve import PushError, push
from wrench_sieve.cli import main
from wrench_sieve.config import Config
from wrench_sieve.loaders import load_dataset
from wrench_sieve.runner import run_checks
from wrench_sieve.upload import CARD_END, CARD_START, splice_health_section

BAD = [4, 7, 9, 12, 18]  # 15 needs the URDF


class FakeHub:
    """Stands in for huggingface_hub.HfApi; snapshots the folder at upload time."""

    def __init__(self, logged_in=True, remote_card=None):
        self.logged_in = logged_in
        self.remote_card = remote_card
        self.calls: list[tuple[str, dict]] = []
        self.files: dict[str, bytes] = {}

    def whoami(self):
        if not self.logged_in:
            raise RuntimeError("401 Unauthorized")
        return {"name": "tester"}

    def create_repo(self, repo_id, **kw):
        self.calls.append(("create_repo", {"repo_id": repo_id, **kw}))

    def create_branch(self, repo_id, **kw):
        self.calls.append(("create_branch", {"repo_id": repo_id, **kw}))

    def file_exists(self, repo_id, filename, **kw):
        return self.remote_card is not None

    def hf_hub_download(self, repo_id, filename, **kw):
        path = Path(tempfile.mkdtemp()) / "README.md"
        path.write_text(self.remote_card)
        return str(path)

    def upload_folder(self, *, folder_path, **kw):
        self.calls.append(("upload_folder", kw))
        root = Path(folder_path)
        self.files = {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}

    def delete_tag(self, repo_id, **kw):
        self.calls.append(("delete_tag", kw))

    def create_tag(self, repo_id, **kw):
        self.calls.append(("create_tag", kw))

    def names(self):
        return [name for name, _ in self.calls]


@pytest.fixture
def broken(demo, tmp_path):
    ds = tmp_path / "broken"
    shutil.copytree(demo / "broken", ds)
    return ds


def test_block_policy_uploads_nothing(broken):
    hub = FakeHub()
    result = push(broken, "org/demo", api=hub)
    assert not result.uploaded
    assert "5 of 20 episodes have errors" in result.blocked_reason
    assert hub.calls == []


def test_exclude_uploads_a_clean_reindexed_copy(broken):
    hub = FakeHub()
    result = push(broken, "org/demo", "exclude", api=hub)
    assert result.uploaded and result.excluded == BAD
    assert result.episode_map[13] == 9 and 12 not in result.episode_map

    upload = hub.calls[hub.names().index("upload_folder")][1]
    assert upload["repo_type"] == "dataset" and upload["delete_patterns"] == ["data/*", "meta/*", "videos/*"]
    assert ("create_tag", {"tag": "v3.0", "revision": None, "repo_type": "dataset", "exist_ok": True}) in hub.calls

    info = json.loads(hub.files["meta/info.json"])
    assert info["total_episodes"] == 15 and info["splits"] == {"train": "0:15"}
    stats = json.loads(hub.files["meta/stats.json"])
    assert np.isfinite(stats["observation.state"]["mean"]).all()  # the NaN episode is gone

    report = json.loads(hub.files["sieve_report.json"])
    assert report["upload"]["excluded_episodes"] == BAD
    card = hub.files["README.md"].decode()
    assert "| Episodes excluded | 5 (4, 7, 9, 12, 18) |" in card and "LeRobot" in card
    assert "| Checks skipped | `joint_limits` (no URDF or joint limits given) |" in card

    # The staged copy is itself a healthy dataset: every check passes on it.
    config = Config()
    recheck = run_checks(load_dataset(result.staging, config=config), config, jobs=2)
    assert recheck.findings == [] and len(recheck.episodes) == 15
    data = pd.read_parquet(result.staging / "data/chunk-000/file-000.parquet")
    assert (data["index"].to_numpy() == np.arange(len(data))).all()
    assert info["total_frames"] == len(data)


def test_exclude_with_urdf_drops_all_six_faults(demo, broken):
    config = Config()
    config.robot["urdf"] = str(demo / "robot.urdf")
    result = push(broken, "org/demo", "exclude", config=config, api=FakeHub())
    assert result.uploaded and result.excluded == [4, 7, 9, 12, 15, 18]


def test_warn_uploads_everything(broken):
    hub = FakeHub()
    result = push(broken, "org/demo", "warn", api=hub)
    assert result.uploaded and result.excluded == [] and result.episodes_uploaded == 20
    assert "| Episodes with errors (uploaded) | 5 (4, 7, 9, 12, 18) |" in hub.files["README.md"].decode()
    assert json.loads(hub.files["meta/info.json"])["total_episodes"] == 20


def test_clean_dataset_passes_block(demo, tmp_path):
    hub = FakeHub()
    result = push(demo / "clean", "org/demo", report_dir=tmp_path, private=True, revision="batch-7", api=hub)
    assert result.uploaded
    assert ("create_repo", {"repo_id": "org/demo", "repo_type": "dataset", "private": True, "exist_ok": True}) in hub.calls
    assert hub.calls[hub.names().index("upload_folder")][1]["revision"] == "batch-7"
    assert "create_branch" in hub.names()


def test_report_reused_until_dataset_changes(broken):
    first = push(broken, "org/demo", dry_run=True)
    assert not first.reused_report
    again = push(broken, "org/demo", dry_run=True)
    assert again.reused_report
    (broken / "sieve.toml").write_text("[checks.short_episode]\nmin_seconds = 0.5\n")
    assert not push(broken, "org/demo", dry_run=True).reused_report


def test_existing_card_keeps_its_text(broken):
    (broken / "README.md").write_text("---\nlicense: mit\n---\n\n# Pick cube\n\nRecorded by hand.\n")
    hub = FakeHub()
    push(broken, "org/demo", "exclude", api=hub)
    card = hub.files["README.md"].decode()
    assert card.startswith("---\nlicense: mit") and "Recorded by hand." in card and CARD_START in card
    # The user's own README was not written through the staging link.
    assert CARD_START not in (broken / "README.md").read_text()


def test_remote_card_is_reused_when_no_local_one(broken):
    hub = FakeHub(remote_card="# Hub card\n\nWritten on the Hub.\n")
    push(broken, "org/demo", "exclude", api=hub)
    assert "Written on the Hub." in hub.files["README.md"].decode()


def test_health_section_is_replaced_not_duplicated():
    card = splice_health_section("# Title\n", f"{CARD_START}\nold\n{CARD_END}")
    card = splice_health_section(card, f"{CARD_START}\nnew\n{CARD_END}")
    assert card.count(CARD_START) == 1 and "new" in card and "old" not in card


def test_not_logged_in_is_a_tool_error(broken):
    with pytest.raises(PushError, match="hf auth login"):
        push(broken, "org/demo", "exclude", api=FakeHub(logged_in=False))


def test_dataset_level_errors_block_exclude(broken):
    info = json.loads((broken / "meta" / "info.json").read_text())
    info["total_frames"] += 1
    (broken / "meta" / "info.json").write_text(json.dumps(info))
    result = push(broken, "org/demo", "exclude", api=FakeHub())
    assert not result.uploaded and "dataset-level" in result.blocked_reason


def test_mcap_exclude_drops_files(demo, tmp_path):
    hub = FakeHub()
    result = push(demo / "broken_mcap", "org/raw", "exclude", report_dir=tmp_path, api=hub)
    assert result.uploaded and {4, 7, 9} <= set(result.excluded)
    names = {n for n in hub.files if n.endswith(".mcap")}
    assert "episode_004.mcap" not in names and "episode_000.mcap" in names
    assert len(names) == 20 - len(result.excluded)
    assert "create_tag" not in hub.names()


def test_cli_push_exit_codes(broken, capsys):
    assert main(["push", str(broken), "--repo", "org/demo", "--quiet"]) == 1
    out = capsys.readouterr().out
    assert "Upload blocked" in out and "--policy exclude" in out
    assert main(["push", str(broken), "--repo", "org/demo", "--policy", "exclude", "--dry-run", "--quiet"]) == 0
    assert "Dry run: would upload 15 episodes" in capsys.readouterr().out
    assert main(["push", str(broken), "--repo", "not-a-repo"]) == 2
