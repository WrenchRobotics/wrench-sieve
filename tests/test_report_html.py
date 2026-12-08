"""Milestone 4: report.html, with each finding linked to its moment in Replay."""

import pytest

from wrench_sieve.cli import main
from wrench_sieve.html_report import ReplayTemplateError, replay_link, validate_replay_url
from wrench_sieve.model import Finding, Severity

REPLAY = "https://replay.example/?d={dataset}&ep={episode}&t={t}"


def test_check_writes_html_with_replay_links(demo, tmp_path):
    assert main(["check", str(demo / "broken"), "--report-dir", str(tmp_path), "--replay-url", REPLAY, "--quiet"]) == 1
    page = (tmp_path / "report.html").read_text()
    assert page.startswith("<!DOCTYPE html>")
    assert page.count('<tr data-status="error">') == 5  # incl. episode 18's action spike
    assert page.count('<tr data-status="passed">') == 15
    # No URDF was given, so joint_limits shows as skipped.
    assert '<span class="pill skipped">skipped</span>' in page
    # Episode 4's camera freezes at 1.0 s; its link opens Replay there.
    assert "https://replay.example/?d=broken&amp;ep=4&amp;t=1.00" in page
    assert "Open in Replay" in page


def test_html_without_replay_url_explains_how_to_link(demo, tmp_path):
    main(["check", str(demo / "clean"), "--report-dir", str(tmp_path), "--quiet"])
    page = (tmp_path / "report.html").read_text()
    assert "Open in Replay" not in page
    assert "replay_url" in page
    assert page.count('<tr data-status="passed">') == 20


def test_replay_link_encodes_values():
    f = Finding("frozen_stream", Severity.ERROR, "x", episode=3, t_start=1.234, stream="cam a/b")
    url = replay_link("https://r/{dataset}?ep={episode}&t={t}&s={stream}", "my set", f)
    assert url == "https://r/my%20set?ep=3&t=1.23&s=cam%20a%2Fb"
    assert replay_link("https://r/{episode}", "d", Finding("schema", Severity.ERROR, "x")) is None


def test_messages_are_escaped(demo, tmp_path):
    from wrench_sieve.html_report import render_html
    from wrench_sieve.report import Report

    report = Report.read_json(_report(demo, tmp_path))
    report.findings.append(Finding("schema", Severity.ERROR, "<script>alert(1)</script>"))
    page = render_html(report)
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;" in page


def test_bad_replay_template_is_rejected(demo, tmp_path):
    with pytest.raises(ReplayTemplateError):
        validate_replay_url("https://r/{episode}/{frame}")
    assert main(["check", str(demo / "clean"), "--report-dir", str(tmp_path), "--replay-url", "https://r/{nope}"]) == 2


def _report(demo, tmp_path):
    main(["check", str(demo / "broken"), "--report-dir", str(tmp_path), "--quiet"])
    return tmp_path / "report.json"
