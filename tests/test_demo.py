"""The demo data double as the test suite: every injected fault must be caught
by the check meant for it, and the clean dataset must pass untouched."""

import json
import shutil

import pytest

from wrench_sieve.cli import main
from wrench_sieve.config import Config
from wrench_sieve.loaders import load_dataset
from wrench_sieve.model import Severity
from wrench_sieve.report import Report
from wrench_sieve.runner import run_checks

# Faults caught as errors without a URDF. Episode 15 (joint limits) needs the
# URDF; see test_robot.py.
EXPECTED = {
    4: "frozen_stream",
    7: "invalid_values",
    9: "timestamps",
    12: "video_alignment",
    18: "action_spikes",
}


def check(path, **cfg):
    config = Config.load(None, path if path.is_dir() else None)
    return run_checks(load_dataset(path, config=config), config, jobs=2)


def test_clean_dataset_has_no_findings(demo):
    report = check(demo / "clean")
    assert report.findings == []
    assert report.passed()


def test_each_fault_caught_by_its_check(demo):
    report = check(demo / "broken")
    caught = {(f.episode, f.check) for f in report.findings if f.severity == Severity.ERROR}
    for episode, check_id in EXPECTED.items():
        assert (episode, check_id) in caught, f"episode {episode} not caught by {check_id}"
    assert report.failing_episodes() == sorted(EXPECTED)


def test_fault_times_point_at_the_fault(demo):
    report = check(demo / "broken")
    by_ep = {f.episode: f for f in report.findings}
    assert by_ep[4].t_start == pytest.approx(1.0, abs=0.05)
    assert by_ep[4].t_end - by_ep[4].t_start == pytest.approx(3.0, abs=0.1)
    assert by_ep[7].t_start == pytest.approx(2.0, abs=0.05)
    assert by_ep[9].t_start == pytest.approx(2.0, abs=0.05)


def test_mcap_recordings(demo):
    report = check(demo / "broken_mcap")
    caught = {(f.episode, f.check) for f in report.findings}
    assert {(4, "frozen_stream"), (7, "invalid_values"), (9, "timestamps")} <= caught
    # A gap shared by every topic is one problem, reported once.
    assert sum(1 for f in report.findings if f.episode == 9 and f.check == "timestamps") == 1


def test_metadata_mismatch_is_caught(demo, tmp_path):
    ds = tmp_path / "ds"
    shutil.copytree(demo / "clean", ds)
    info = json.loads((ds / "meta" / "info.json").read_text())
    info["total_frames"] += 5
    info["codebase_version"] = "v2.1"
    (ds / "meta" / "info.json").write_text(json.dumps(info))
    messages = [f.message for f in check(ds).findings if f.check == "schema"]
    assert any("total_frames" in m for m in messages)
    assert any("v3.0 only" in m for m in messages)


def test_missing_video_is_caught(demo, tmp_path):
    ds = tmp_path / "ds"
    shutil.copytree(demo / "clean", ds)
    for mp4 in ds.glob("videos/**/*.mp4"):
        mp4.unlink()
    report = check(ds)
    assert len(report.failing_episodes()) == 20
    assert all(f.check == "schema" for f in report.findings)


def test_short_episode_warns(demo, tmp_path):
    ds = tmp_path / "ds"
    shutil.copytree(demo / "clean", ds)
    (ds / "sieve.toml").write_text("[checks.short_episode]\nmin_seconds = 100\n")
    report = check(ds)
    assert {f.check for f in report.findings} == {"short_episode"}
    assert report.passed()  # warnings do not fail by default
    assert not report.passed(Severity.WARNING)


def test_disabled_check_does_not_run(demo, tmp_path):
    ds = tmp_path / "ds"
    shutil.copytree(demo / "broken", ds)
    (ds / "sieve.toml").write_text('[checks]\ndisabled = ["frozen_stream"]\n')
    report = check(ds)
    assert "frozen_stream" not in report.checks
    assert 4 not in report.failing_episodes()


def test_cli_exit_codes_and_report(demo, tmp_path, capsys):
    assert main(["check", str(demo / "clean"), "--report-dir", str(tmp_path / "a")]) == 0
    assert main(["check", str(demo / "broken"), "--report-dir", str(tmp_path / "b")]) == 1
    assert main(["check", str(tmp_path / "nope")]) == 2
    report = Report.read_json(tmp_path / "b" / "report.json")
    assert report.failing_episodes() == sorted(EXPECTED)
    assert "frozen_stream" in capsys.readouterr().out
