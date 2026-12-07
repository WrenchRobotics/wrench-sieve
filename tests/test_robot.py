"""Milestone 6: joint limits, action spikes and embodiment drift."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from wrench_sieve.checks.robot import normalize_joint_name, read_urdf_limits
from wrench_sieve.cli import main
from wrench_sieve.config import Config
from wrench_sieve.loaders import load_dataset
from wrench_sieve.model import Dataset, Episode, Role, Severity, Stream, StreamKind
from wrench_sieve.report import Report
from wrench_sieve.runner import run_checks

ROBOT_CHECKS = {"joint_limits", "action_spikes", "embodiment_drift"}


def check(path, urdf=None, **checks):
    config = Config.load(None, path if path.is_dir() else None)
    if urdf:
        config.robot["urdf"] = str(urdf)
    for check_id, settings in checks.items():
        config.data["checks"][check_id].update(settings)
    return run_checks(load_dataset(path, config=config), config, jobs=2)


# --------------------------------------------------------------------------- demo data
def test_robot_faults_are_caught_as_errors(demo):
    report = check(demo / "broken", urdf=demo / "robot.urdf")
    robot = {(f.episode, f.check) for f in report.findings if f.check in ROBOT_CHECKS}
    assert (15, "joint_limits") in robot and (18, "action_spikes") in robot
    assert all(f.severity == Severity.ERROR for f in report.findings if f.check in ROBOT_CHECKS)
    assert report.failing_episodes() == [4, 7, 9, 12, 15, 18]


def test_fault_times_and_joints(demo):
    report = check(demo / "broken", urdf=demo / "robot.urdf")
    limit = next(f for f in report.findings if f.check == "joint_limits" and f.stream == "action")
    assert limit.episode == 15 and limit.t_start == pytest.approx(2.0, abs=0.05)
    assert "left_joint4" in limit.message and "upper limit 2.6" in limit.message
    spike = next(f for f in report.findings if f.check == "action_spikes")
    assert spike.episode == 18 and spike.t_start == pytest.approx(1.5, abs=0.05)
    assert "right_gripper" in spike.message


def test_clean_dataset_passes_robot_checks(demo):
    report = check(demo / "clean", urdf=demo / "robot.urdf")
    assert report.findings == [] and report.skipped == {}
    assert ROBOT_CHECKS <= set(report.checks)


def test_joint_limits_skipped_without_urdf(demo, tmp_path, capsys):
    report = check(demo / "clean")
    assert report.findings == []
    assert "joint_limits" not in report.checks and "--urdf" in report.skipped["joint_limits"]
    assert "joint_limits skipped" in report.render_text()

    assert main(["check", str(demo / "clean"), "--report-dir", str(tmp_path)]) == 0
    saved = Report.read_json(tmp_path / "report.json")
    assert "joint_limits" in saved.skipped
    assert "skipped" in (tmp_path / "report.html").read_text()


def test_cli_urdf_flag(demo, tmp_path, capsys):
    args = ["check", str(demo / "broken"), "--report-dir", str(tmp_path)]
    assert main(args + ["--urdf", str(demo / "robot.urdf")]) == 1
    assert "joint_limits" in capsys.readouterr().out
    assert "joint_limits" in Report.read_json(tmp_path / "report.json").checks


def test_mcap_recordings(demo):
    # broken_mcap/sieve.toml points at ../robot.urdf; joint names come from the messages.
    report = check(demo / "broken_mcap")
    caught = {(f.episode, f.check) for f in report.findings}
    assert {(15, "joint_limits"), (18, "action_spikes")} <= caught
    assert not any(f.check == "embodiment_drift" for f in report.findings)


def test_limits_from_config_and_units(demo, tmp_path):
    ds = tmp_path / "ds"
    shutil.copytree(demo / "clean", ds)
    (ds / "sieve.toml").write_text("[checks.joint_limits]\nlimits = { left_joint1 = [-0.1, 0.1] }\n")
    report = check(ds)
    assert {f.check for f in report.findings} == {"joint_limits"}
    assert all("left_joint1" in f.message or "more joint-limit" in f.message for f in report.findings)

    # Degrees: the same URDF limit of 2.6 rad becomes about 149 deg, so nothing in
    # the clean data (under 1 rad) is near it, and ep 15's 3.2 is no longer past it.
    (ds / "sieve.toml").write_text('[robot]\nurdf = "../robot.urdf"\njoint_units = "deg"\n')
    shutil.copy(demo / "robot.urdf", tmp_path / "robot.urdf")
    assert check(ds).findings == []


def test_unmatched_joint_names_skip(demo, tmp_path):
    urdf = tmp_path / "other.urdf"
    urdf.write_text(
        '<robot name="x"><joint name="shoulder" type="revolute"><limit lower="-1" upper="1"/></joint></robot>'
    )
    report = check(demo / "clean", urdf=urdf)
    assert "no joint names match" in report.skipped["joint_limits"]
    assert "shoulder" in report.skipped["joint_limits"] and "left_joint1" in report.skipped["joint_limits"]


def test_unreadable_urdf_is_an_error(demo, tmp_path):
    report = check(demo / "clean", urdf=tmp_path / "missing.urdf")
    assert [f.check for f in report.dataset_level()] == ["joint_limits"]
    assert "Could not read URDF" in report.dataset_level()[0].message


def test_urdf_change_invalidates_config_hash(demo, tmp_path):
    urdf = tmp_path / "robot.urdf"
    shutil.copy(demo / "robot.urdf", urdf)
    config = Config()
    config.robot["urdf"] = str(urdf)
    before = config.fingerprint()
    urdf.write_text(urdf.read_text().replace('upper="2.6"', 'upper="2.0"'))
    assert config.fingerprint() != before


def test_read_urdf_limits(tmp_path):
    urdf = tmp_path / "r.urdf"
    urdf.write_text(
        "<robot name='r'>"
        "<joint name='a' type='revolute'><limit lower='-3.14159265' upper='1.5707963'/></joint>"
        "<joint name='b' type='prismatic'><limit lower='0' upper='0.04'/></joint>"
        "<joint name='c' type='continuous'/>"
        "<joint name='d' type='fixed'/>"
        "<joint name='e' type='revolute'><limit effort='1'/></joint>"
        "</robot>"
    )
    assert read_urdf_limits(urdf) == {"a": (pytest.approx(-np.pi), pytest.approx(np.pi / 2)), "b": (0.0, 0.04)}
    deg = read_urdf_limits(urdf, "deg")
    assert deg["a"] == (pytest.approx(-180), pytest.approx(90)) and deg["b"] == (0.0, 0.04)


def test_normalize_joint_name():
    assert normalize_joint_name("Shoulder_Pan.pos") == "shoulder_pan"
    assert normalize_joint_name("elbow_position") == "elbow"
    assert normalize_joint_name("wrist") == "wrist"


# --------------------------------------------------------------------------- synthetic episodes
def make_episode(idx, action, fps=30.0, names=None, extra_streams=()):
    t = np.arange(len(action)) / fps
    streams = {"action": Stream("action", StreamKind.NUMERIC, Role.ACTION, t, np.asarray(action, float), names=names)}
    for name in extra_streams:
        streams[name] = Stream(name, StreamKind.NUMERIC, Role.OTHER, t, np.zeros((len(t), 1)))
    return Episode(index=idx, fps=fps, streams=streams, source=f"ep{idx}")


def run_on(episodes, **checks):
    by_idx = {ep.index: ep for ep in episodes}
    ds = Dataset(
        root=Path("."), format="mcap", fps=None, robot_type=None, info={},
        episode_ids=sorted(by_idx), load_episode=by_idx.__getitem__,
    )
    config = Config()
    config.data["checks"]["disabled"] = [c for c in ("schema", "timestamps", "frozen_stream", "video_alignment", "short_episode")]
    for check_id, settings in checks.items():
        config.data["checks"][check_id].update(settings)
    return run_checks(ds, config, jobs=1)


def smooth(n=90, dims=2):
    t = np.arange(n)[:, None] / 30
    return 0.5 * np.sin(2 * np.pi * 0.3 * t + np.arange(dims))


def test_gripper_steps_are_not_spikes_but_blips_are():
    grip = np.repeat([0.0, 1.0, 0.0], 30)[:, None]
    assert run_on([make_episode(0, grip)]).findings == []

    blip = grip.copy()
    blip[45] = 0.0  # one frame of "open" while closed
    two = grip.copy()
    two[10:12] = 1.0  # two frames: still a spike with max_spike_frames = 2
    report = run_on([make_episode(0, blip), make_episode(1, two)])
    assert [(f.episode, f.t_start) for f in report.findings] == [(0, pytest.approx(1.5)), (1, pytest.approx(10 / 30))]
    assert "2 frames" in report.findings[1].message


def test_max_step_flags_lasting_jumps():
    a = smooth()
    a[60:, 0] += 1.0  # a lasting jump: not a spike, but over max_step
    names = ["shoulder.pos", "elbow.pos"]
    assert run_on([make_episode(0, a, names=names)]).findings == []
    report = run_on([make_episode(0, a, names=names)], action_spikes={"max_step": {"shoulder": 0.5}})
    assert len(report.findings) == 1 and "shoulder.pos" in report.findings[0].message
    assert run_on([make_episode(0, a, names=names)], action_spikes={"max_step": {"elbow": 0.5}}).findings == []


def test_spike_findings_are_capped_per_stream():
    a = smooth(300, 1)
    a[10:290:20, 0] += 5.0  # 14 one-frame spikes
    findings = run_on([make_episode(0, a)]).findings
    assert len(findings) == 6 and "9 more action spikes in action." in [f.message for f in findings]


def test_drift_flags_the_odd_episode_out():
    names = ["a", "b"]
    eps = [make_episode(i, smooth(), names=names, extra_streams=["gripper"]) for i in range(5)]
    eps.append(make_episode(5, smooth(dims=3), names=names + ["c"], extra_streams=["gripper"]))  # wider
    eps.append(make_episode(6, smooth(), names=["a", "x"], extra_streams=["gripper"]))  # renamed
    eps.append(make_episode(7, smooth(), fps=15.0, names=names, extra_streams=["gripper"]))  # half rate
    eps.append(make_episode(8, smooth(), names=names))  # lacks gripper
    eps.append(make_episode(9, smooth(), names=names, extra_streams=["gripper", "wrist_cam"]))  # extra stream
    report = run_on(eps)
    drift = {f.episode: f.message for f in report.findings if f.check == "embodiment_drift"}
    assert sorted(drift) == [5, 6, 7, 8, 9]
    assert drift[5] == "action has 3 dimensions; 9 of 10 episodes have 2."
    assert drift[6] == "action names dimension 1 'x'; 8 of 9 episodes call it 'b'."
    assert drift[7].startswith("Runs at 15 fps")
    assert drift[8] == "Lacks gripper, which 8 of 10 episodes have."
    assert drift[9] == "Has wrist_cam, which only 1 of 10 episodes have."


def test_drift_needs_two_episodes():
    assert run_on([make_episode(0, smooth())]).findings == []
