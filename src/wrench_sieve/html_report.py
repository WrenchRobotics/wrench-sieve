"""``report.html``: one self-contained file a person can open, share or attach.

It shows a summary, a per-check tally and a table of every episode. When
``[report] replay_url`` is set, each finding links to that moment in Replay and
each flagged episode number links to its first finding.
"""

from __future__ import annotations

import html
import string
import urllib.parse
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

from .model import Finding, Severity

if TYPE_CHECKING:
    from .report import Report

REPLAY_FIELDS = {"dataset", "episode", "t", "t_end", "check", "stream"}


class ReplayTemplateError(ValueError):
    pass


def validate_replay_url(template: str) -> None:
    """Raise ``ReplayTemplateError`` if ``template`` uses an unknown placeholder."""
    try:
        names = {name for _, name, _, _ in string.Formatter().parse(template) if name is not None}
    except ValueError as exc:
        raise ReplayTemplateError(f"replay_url is not a valid template: {exc}") from exc
    unknown = names - REPLAY_FIELDS
    if unknown:
        raise ReplayTemplateError(
            f"replay_url uses unknown placeholder(s) {', '.join(sorted(unknown))}; "
            f"allowed: {', '.join(sorted(REPLAY_FIELDS))}."
        )


def replay_link(template: str | None, dataset: str, f: Finding) -> str | None:
    if not template or f.episode is None:
        return None
    t = f.t_start if f.t_start is not None else 0.0
    values = {
        "dataset": dataset,
        "episode": f.episode,
        "t": f"{t:.2f}",
        "t_end": "" if f.t_end is None else f"{f.t_end:.2f}",
        "check": f.check,
        "stream": f.stream or "",
    }
    return template.format(**{k: urllib.parse.quote(str(v), safe="") for k, v in values.items()})


def _e(x: object) -> str:
    return html.escape(str(x), quote=True)


def _when(f: Finding) -> str:
    if f.t_start is None:
        return ""
    if f.t_end is None or abs(f.t_end - f.t_start) < 1e-6:
        return f"{f.t_start:.2f} s"
    return f"{f.t_start:.2f}–{f.t_end:.2f} s"


def _finding_html(f: Finding, link: str | None) -> str:
    sev = f.severity.value
    parts = [
        f'<li class="f {sev}">',
        f'<span class="pill {sev}">{_e(sev)}</span>',
        f'<code class="check">{_e(f.check)}</code>',
    ]
    if f.t_start is not None:
        parts.append(f'<span class="when">{_e(_when(f))}</span>')
    parts.append(f'<span class="msg">{_e(f.message)}</span>')
    if link:
        parts.append(f'<a class="replay" href="{_e(link)}" target="_blank" rel="noopener">Open in Replay&nbsp;↗</a>')
    parts.append("</li>")
    return "".join(parts)


def render_html(report: "Report", replay_url: str | None = None, replay_dataset: str | None = None) -> str:
    if replay_url:
        validate_replay_url(replay_url)
    dataset_name = replay_dataset or Path(report.dataset).name

    by_episode: dict[int, list[Finding]] = defaultdict(list)
    dataset_level: list[Finding] = []
    by_check: dict[str, list[Finding]] = defaultdict(list)
    for f in report.findings:
        by_check[f.check].append(f)
        if f.episode is None:
            dataset_level.append(f)
        else:
            by_episode[f.episode].append(f)

    def status(ep: int) -> str:
        items = by_episode.get(ep, [])
        if any(f.severity == Severity.ERROR for f in items):
            return "error"
        if any(f.severity == Severity.WARNING for f in items):
            return "warning"
        return "passed"

    statuses = {ep: status(ep) for ep in report.episodes}
    n_err = sum(1 for s in statuses.values() if s == "error")
    n_warn = sum(1 for s in statuses.values() if s == "warning")
    n_pass = len(statuses) - n_err - n_warn
    verdict = "passed" if report.passed() else "failed"
    fmt = {"lerobot": "LeRobotDataset v3.0", "mcap": "MCAP"}.get(report.format, report.format)
    meta_bits = [fmt]
    if report.robot_type:
        meta_bits.append(report.robot_type)
    if report.fps:
        meta_bits.append(f"{report.fps:g} fps")
    meta_bits += [f"Sieve {report.sieve_version}", report.created_at]

    # ---- per-check table
    check_rows = []
    for check in report.checks:
        items = by_check.get(check, [])
        errs = sum(1 for f in items if f.severity == Severity.ERROR)
        warns = sum(1 for f in items if f.severity == Severity.WARNING)
        eps = len({f.episode for f in items if f.episode is not None})
        state = "error" if errs else "warning" if warns else "passed"
        check_rows.append(
            f'<tr><td><code>{_e(check)}</code></td>'
            f'<td><span class="pill {state}">{"clean" if state == "passed" else state}</span></td>'
            f'<td class="num">{errs or ""}</td><td class="num">{warns or ""}</td><td class="num">{eps or ""}</td></tr>'
        )

    for check, reason in report.skipped.items():
        check_rows.append(
            f'<tr><td><code>{_e(check)}</code></td>'
            f'<td><span class="pill skipped">skipped</span></td>'
            f'<td colspan="3" class="muted">{_e(reason)}</td></tr>'
        )

    # ---- episode table
    episode_rows = []
    for ep in report.episodes:
        items = by_episode.get(ep, [])
        st = statuses[ep]
        first_link = next((replay_link(replay_url, dataset_name, f) for f in items), None)
        ep_cell = (
            f'<a href="{_e(first_link)}" target="_blank" rel="noopener">{ep}</a>' if first_link else str(ep)
        )
        findings = (
            '<ul class="findings">' + "".join(_finding_html(f, replay_link(replay_url, dataset_name, f)) for f in items) + "</ul>"
            if items
            else '<span class="muted">No findings</span>'
        )
        label = {"error": "errors", "warning": "warnings", "passed": "passed"}[st]
        episode_rows.append(
            f'<tr data-status="{st}"><td class="num ep">{ep_cell}</td>'
            f'<td><span class="pill {st}">{label}</span></td><td>{findings}</td></tr>'
        )

    dataset_section = ""
    if dataset_level:
        dataset_section = (
            "<h2>Dataset-level findings</h2><p class=\"muted\">These concern the dataset as a whole, not one episode.</p>"
            '<ul class="findings block">' + "".join(_finding_html(f, None) for f in dataset_level) + "</ul>"
        )

    replay_note = (
        ""
        if replay_url
        else '<p class="muted note">Findings are not linked to Replay. Set <code>[report] replay_url</code> in '
        "<code>sieve.toml</code> (or pass <code>--replay-url</code>) to open each finding at its moment in Replay.</p>"
    )

    return _PAGE.format(
        title=_e(f"Sieve report · {Path(report.dataset).name}"),
        dataset=_e(report.dataset),
        meta=" · ".join(_e(b) for b in meta_bits),
        verdict="passed" if verdict == "passed" else "error",
        verdict_text="Passed" if verdict == "passed" else "Failed",
        n_total=len(statuses),
        n_pass=n_pass,
        n_err=n_err,
        n_warn=n_warn,
        check_rows="".join(check_rows),
        dataset_section=dataset_section,
        replay_note=replay_note,
        episode_rows="".join(episode_rows),
    )


_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
  :root {{
    --bg: #fbfbfa; --fg: #1d1d1f; --muted: #6b6b70; --line: #e4e4e2; --card: #ffffff;
    --err: #c62828; --err-bg: #fdecea; --warn: #9a6400; --warn-bg: #fff4dc;
    --ok: #1e7a3c; --ok-bg: #e7f5ec; --accent: #2457c5;
  }}
  @media (prefers-color-scheme: dark) {{
    :root {{
      --bg: #161618; --fg: #ececee; --muted: #9a9aa0; --line: #2c2c30; --card: #1e1e21;
      --err: #ff8a80; --err-bg: #3a1d1c; --warn: #ffcc66; --warn-bg: #3a2f14;
      --ok: #7fd69b; --ok-bg: #18311f; --accent: #8ab4ff;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: var(--bg); color: var(--fg);
    font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }}
  main {{ max-width: 1100px; margin: 0 auto; padding: 32px 24px 64px; }}
  h1 {{ font-size: 22px; margin: 0 0 4px; display: flex; align-items: center; gap: 12px; }}
  h2 {{ font-size: 16px; margin: 32px 0 8px; }}
  code {{ font: 12.5px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }}
  a {{ color: var(--accent); }}
  .muted {{ color: var(--muted); }}
  .sub {{ color: var(--muted); margin: 0; word-break: break-all; }}
  .tiles {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 24px 0 8px; }}
  .tile {{ background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px; }}
  .tile b {{ display: block; font-size: 26px; font-variant-numeric: tabular-nums; }}
  .tile.error b {{ color: var(--err); }} .tile.warning b {{ color: var(--warn); }} .tile.passed b {{ color: var(--ok); }}
  table {{ width: 100%; border-collapse: collapse; background: var(--card); border: 1px solid var(--line); border-radius: 10px; overflow: hidden; }}
  th, td {{ text-align: left; padding: 8px 12px; border-bottom: 1px solid var(--line); vertical-align: top; }}
  th {{ font-size: 12px; font-weight: 600; color: var(--muted); }}
  tr:last-child td {{ border-bottom: 0; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; width: 1%; white-space: nowrap; }}
  td.ep {{ font-weight: 600; }}
  .pill {{ display: inline-block; font-size: 11.5px; font-weight: 600; padding: 1px 8px; border-radius: 999px; white-space: nowrap; }}
  .pill.error {{ color: var(--err); background: var(--err-bg); }}
  .pill.warning {{ color: var(--warn); background: var(--warn-bg); }}
  .pill.passed, .pill.info {{ color: var(--ok); background: var(--ok-bg); }}
  .pill.skipped {{ color: var(--muted); background: transparent; border: 1px solid var(--line); }}
  h1 .pill {{ font-size: 13px; padding: 2px 10px; }}
  .findings {{ list-style: none; margin: 0; padding: 0; }}
  .findings.block {{ background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 8px 12px; }}
  .f {{ display: flex; flex-wrap: wrap; gap: 4px 10px; align-items: baseline; padding: 3px 0; }}
  .f .pill {{ display: none; }}
  .findings.block .f .pill {{ display: inline-block; }}
  .f .check {{ color: var(--muted); }}
  .f.error .check {{ color: var(--err); }} .f.warning .check {{ color: var(--warn); }}
  .f .when {{ font-variant-numeric: tabular-nums; color: var(--muted); white-space: nowrap; }}
  .f .msg {{ flex: 1 1 320px; }}
  .f .replay {{ white-space: nowrap; font-weight: 500; text-decoration: none; }}
  .f .replay:hover {{ text-decoration: underline; }}
  .filters {{ display: flex; gap: 6px; margin: 0 0 10px; }}
  .filters button {{ font: inherit; font-size: 13px; padding: 4px 12px; border-radius: 999px; cursor: pointer;
    border: 1px solid var(--line); background: var(--card); color: var(--fg); }}
  .filters button[aria-pressed="true"] {{ background: var(--fg); color: var(--bg); border-color: var(--fg); }}
  .note {{ margin: 0 0 10px; }}
  .head {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; margin: 32px 0 10px; }}
  .head h2, .head .filters {{ margin: 0; }}
  @media (max-width: 640px) {{ .tiles {{ grid-template-columns: repeat(2, 1fr); }} }}
</style>
</head>
<body>
<main>
  <h1>Sieve report <span class="pill {verdict}">{verdict_text}</span></h1>
  <p class="sub"><code>{dataset}</code></p>
  <p class="sub">{meta}</p>

  <div class="tiles">
    <div class="tile"><span class="muted">Episodes</span><b>{n_total}</b></div>
    <div class="tile passed"><span class="muted">Passed</span><b>{n_pass}</b></div>
    <div class="tile error"><span class="muted">With errors</span><b>{n_err}</b></div>
    <div class="tile warning"><span class="muted">Warnings only</span><b>{n_warn}</b></div>
  </div>

  <h2>Checks</h2>
  <table>
    <thead><tr><th>Check</th><th>Result</th><th class="num">Errors</th><th class="num">Warnings</th><th class="num">Episodes</th></tr></thead>
    <tbody>{check_rows}</tbody>
  </table>

  {dataset_section}

  <div class="head"><h2>Episodes</h2>
    <div class="filters" role="group" aria-label="Filter episodes">
      <button type="button" data-filter="all" aria-pressed="false">All</button>
      <button type="button" data-filter="flagged" aria-pressed="true">Flagged</button>
      <button type="button" data-filter="error" aria-pressed="false">Errors</button>
      <button type="button" data-filter="warning" aria-pressed="false">Warnings</button>
      <button type="button" data-filter="passed" aria-pressed="false">Passed</button>
    </div>
  </div>
  {replay_note}
  <table id="episodes">
    <thead><tr><th class="num">Episode</th><th>Status</th><th>Findings</th></tr></thead>
    <tbody>{episode_rows}</tbody>
  </table>
  <p class="muted" id="empty" hidden>No episodes match this filter.</p>
</main>
<script>
(function () {{
  var buttons = document.querySelectorAll(".filters button");
  var rows = document.querySelectorAll("#episodes tbody tr");
  function apply(filter) {{
    var shown = 0;
    rows.forEach(function (r) {{
      var s = r.getAttribute("data-status");
      var on = filter === "all" || s === filter || (filter === "flagged" && s !== "passed");
      r.hidden = !on; if (on) shown++;
    }});
    buttons.forEach(function (b) {{ b.setAttribute("aria-pressed", String(b.getAttribute("data-filter") === filter)); }});
    document.getElementById("empty").hidden = shown > 0;
  }}
  buttons.forEach(function (b) {{ b.addEventListener("click", function () {{ apply(b.getAttribute("data-filter")); }}); }});
  var flagged = Array.prototype.some.call(rows, function (r) {{ return r.getAttribute("data-status") !== "passed"; }});
  apply(flagged ? "flagged" : "all");
}})();
</script>
</body>
</html>
"""
