from __future__ import annotations

import html
import json
from datetime import datetime, timezone

import pandas as pd


def _clean_text(value: object, fallback: str = "") -> str:
    if value is None or pd.isna(value):
        return fallback
    text = " ".join(str(value).strip().split())
    return text or fallback


def _rounded(value: object, digits: int) -> float | None:
    if value is None or pd.isna(value):
        return None
    return round(float(value), digits)


def _distribution(frame: pd.DataFrame, column: str, key_name: str) -> list[dict[str, object]]:
    counts = frame[column].fillna("Unknown").value_counts().reset_index()
    counts.columns = [key_name, "count"]
    return counts.to_dict("records")


def build_dashboard_payload(case_study_df: pd.DataFrame) -> dict[str, object]:
    required = {
        "case_id",
        "split",
        "ts_hour",
        "segment_id",
        "primary_borough",
        "route_label",
        "directions_involved_text",
        "attribution_label",
        "attribution_family",
        "attribution_confidence",
        "peak_direction",
        "peak_anomaly_direction",
        "peak_anomaly_severity",
        "peak_residual",
        "total_abs_residual",
        "max_abs_residual_robust_zscore",
        "dfai",
        "dfai_robust_zscore",
        "dfai_regime",
        "case_rank_score",
        "case_title",
        "case_narrative",
    }
    missing = required.difference(case_study_df.columns)
    if missing:
        raise ValueError(f"case_study_df is missing required columns: {sorted(missing)}")

    frame = case_study_df.copy()
    frame["ts_hour"] = pd.to_datetime(frame["ts_hour"])
    frame["primary_borough"] = frame["primary_borough"].map(lambda value: _clean_text(value, "Unknown"))
    frame["route_label"] = frame["route_label"].map(lambda value: _clean_text(value, "Unknown route"))
    frame["split"] = frame["split"].map(lambda value: _clean_text(value, "unknown"))
    frame["attribution_label"] = frame["attribution_label"].map(lambda value: _clean_text(value, "unknown"))
    frame["attribution_family"] = frame["attribution_family"].map(lambda value: _clean_text(value, "unknown"))
    frame["attribution_confidence"] = frame["attribution_confidence"].map(
        lambda value: _clean_text(value, "unknown")
    )
    frame["peak_anomaly_severity"] = frame["peak_anomaly_severity"].map(
        lambda value: _clean_text(value, "unknown")
    )
    frame["dfai_regime"] = frame["dfai_regime"].map(lambda value: _clean_text(value, "unknown"))
    frame = frame.sort_values(["case_rank_score", "ts_hour"], ascending=[False, False]).reset_index(drop=True)

    records: list[dict[str, object]] = []
    for row in frame.itertuples(index=False):
        records.append(
            {
                "case_id": row.case_id,
                "split": row.split,
                "ts_hour": pd.Timestamp(row.ts_hour).isoformat(),
                "date": str(pd.Timestamp(row.ts_hour).date()),
                "hour": int(pd.Timestamp(row.ts_hour).hour),
                "segment_id": int(row.segment_id),
                "borough": row.primary_borough,
                "route_label": row.route_label,
                "directions_involved_text": row.directions_involved_text,
                "attribution_label": row.attribution_label,
                "attribution_family": row.attribution_family,
                "attribution_confidence": row.attribution_confidence,
                "peak_direction": row.peak_direction,
                "peak_anomaly_direction": row.peak_anomaly_direction,
                "peak_anomaly_severity": row.peak_anomaly_severity,
                "peak_residual": _rounded(row.peak_residual, 1),
                "total_abs_residual": _rounded(row.total_abs_residual, 1),
                "residual_robust_zscore": _rounded(row.max_abs_residual_robust_zscore, 2),
                "dfai": _rounded(row.dfai, 3),
                "dfai_robust_zscore": _rounded(row.dfai_robust_zscore, 2),
                "dfai_regime": row.dfai_regime,
                "case_rank_score": _rounded(row.case_rank_score, 2),
                "case_title": row.case_title,
                "case_narrative": row.case_narrative,
            }
        )

    summary = {
        "case_count": int(len(frame)),
        "directional_case_count": int(frame["attribution_label"].eq("directional_candidate").sum()),
        "weather_like_case_count": int(frame["attribution_label"].eq("weather_like_candidate").sum()),
        "demand_surge_case_count": int(frame["attribution_label"].eq("demand_surge_candidate").sum()),
        "high_confidence_case_count": int(frame["attribution_confidence"].eq("high").sum()),
        "earliest_case_ts": pd.Timestamp(frame["ts_hour"].min()).isoformat() if not frame.empty else None,
        "latest_case_ts": pd.Timestamp(frame["ts_hour"].max()).isoformat() if not frame.empty else None,
        "by_label": _distribution(frame, "attribution_label", "label"),
        "by_borough": _distribution(frame, "primary_borough", "borough"),
        "by_split": _distribution(frame, "split", "split"),
        "by_confidence": _distribution(frame, "attribution_confidence", "confidence"),
    }
    filters = {
        "boroughs": sorted(frame["primary_borough"].dropna().unique().tolist()),
        "labels": sorted(frame["attribution_label"].dropna().unique().tolist()),
        "splits": sorted(frame["split"].dropna().unique().tolist()),
        "confidences": sorted(frame["attribution_confidence"].dropna().unique().tolist()),
        "severities": sorted(frame["peak_anomaly_severity"].dropna().unique().tolist()),
    }
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
        "filters": filters,
        "records": records,
    }


def render_case_dashboard_html(
    payload: dict[str, object],
    *,
    report_title: str = "Relaxed STGCN Case Dashboard",
) -> str:
    escaped_title = html.escape(report_title)
    payload_json = json.dumps(payload).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{escaped_title}</title>
  <style>
    :root {{
      --bg: #f5efe4;
      --panel: rgba(255,255,255,0.86);
      --ink: #1b2838;
      --muted: #5e6a78;
      --accent: #c4582d;
      --accent-soft: #f2d4c6;
      --cool: #196978;
      --cool-soft: #d4ebee;
      --line: rgba(27,40,56,0.12);
      --shadow: 0 18px 44px rgba(27,40,56,0.08);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      color: var(--ink);
      background:
        radial-gradient(circle at top left, rgba(196,88,45,0.12), transparent 26%),
        radial-gradient(circle at top right, rgba(25,105,120,0.14), transparent 20%),
        linear-gradient(180deg, #faf6ef 0%, #f2eadf 100%);
      font-family: "Segoe UI Variable Text", "Avenir Next", "Trebuchet MS", sans-serif;
    }}
    .page {{ width: min(1440px, calc(100vw - 28px)); margin: 0 auto; padding: 22px 0 36px; }}
    .hero, .panel, .toolbar, .metric {{ background: var(--panel); border: 1px solid var(--line); box-shadow: var(--shadow); }}
    .hero {{
      border-radius: 26px; padding: 24px; overflow: hidden;
      background: linear-gradient(135deg, rgba(255,252,246,0.96), rgba(245,238,228,0.9));
    }}
    .eyebrow {{ text-transform: uppercase; letter-spacing: .12em; font-size: 12px; color: var(--cool); font-weight: 700; }}
    h1, h2, h3 {{ margin: 0; font-family: "Palatino Linotype", "Book Antiqua", serif; }}
    h1 {{ font-size: clamp(32px, 5vw, 52px); line-height: 1; margin-top: 10px; max-width: 12ch; }}
    .hero p {{ margin: 14px 0 0; max-width: 72ch; color: var(--muted); line-height: 1.65; }}
    .hero-meta {{ display: flex; flex-wrap: wrap; gap: 10px; margin-top: 16px; }}
    .pill {{ border-radius: 999px; padding: 8px 12px; border: 1px solid var(--line); background: rgba(255,255,255,0.7); color: var(--muted); font-size: 13px; }}
    .metrics {{ display: grid; grid-template-columns: repeat(5, minmax(0,1fr)); gap: 12px; margin-top: 16px; }}
    .metric {{ border-radius: 18px; padding: 16px; }}
    .metric-label {{ text-transform: uppercase; letter-spacing: .08em; font-size: 12px; color: var(--muted); font-weight: 700; }}
    .metric-value {{ margin-top: 8px; font-size: clamp(24px, 3vw, 38px); font-weight: 800; line-height: 1; }}
    .toolbar {{ border-radius: 20px; padding: 18px; margin-top: 16px; }}
    .toolbar-grid {{ display: grid; grid-template-columns: 2fr repeat(5, minmax(0,1fr)); gap: 12px; }}
    label {{ display: grid; gap: 6px; font-size: 12px; text-transform: uppercase; letter-spacing: .08em; color: var(--muted); font-weight: 700; }}
    input, select {{
      width: 100%; border: 1px solid var(--line); border-radius: 12px; background: rgba(255,255,255,0.9);
      padding: 11px 12px; font: inherit; color: var(--ink);
    }}
    .toolbar-foot {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-top: 12px; color: var(--muted); font-size: 13px; }}
    button {{
      border: 0; border-radius: 999px; padding: 10px 14px; background: var(--ink); color: #fff; font-weight: 700; cursor: pointer;
    }}
    .layout {{ display: grid; grid-template-columns: 300px minmax(0,1fr) 380px; gap: 16px; margin-top: 16px; }}
    .panel {{ border-radius: 22px; padding: 18px; min-height: 180px; }}
    .panel-sub {{ margin-top: 6px; color: var(--muted); font-size: 13px; line-height: 1.5; }}
    .stack {{ display: grid; gap: 10px; margin-top: 14px; }}
    .dist-row {{ display: grid; gap: 6px; }}
    .dist-meta {{ display: flex; justify-content: space-between; gap: 10px; font-size: 13px; }}
    .track {{ height: 10px; border-radius: 999px; background: rgba(27,40,56,0.08); overflow: hidden; }}
    .fill {{ height: 100%; border-radius: inherit; background: linear-gradient(90deg, var(--accent), #ef9b5e); }}
    .fill.cool {{ background: linear-gradient(90deg, var(--cool), #58a5b2); }}
    .table-wrap {{ margin-top: 14px; max-height: 900px; overflow: auto; border: 1px solid var(--line); border-radius: 16px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ padding: 12px 10px; text-align: left; border-bottom: 1px solid rgba(27,40,56,0.08); vertical-align: top; }}
    th {{ position: sticky; top: 0; background: #fffaf4; z-index: 1; text-transform: uppercase; letter-spacing: .06em; font-size: 11px; color: var(--muted); }}
    tbody tr {{ cursor: pointer; background: rgba(255,255,255,0.64); }}
    tbody tr:hover {{ background: rgba(25,105,120,0.08); }}
    tbody tr.active {{ background: rgba(196,88,45,0.12); }}
    .tag-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 12px 0 14px; }}
    .tag {{ border-radius: 999px; padding: 6px 10px; font-size: 12px; font-weight: 700; }}
    .tag.hot {{ background: var(--accent-soft); color: #7e3419; }}
    .tag.cool {{ background: var(--cool-soft); color: #165966; }}
    .tag.ink {{ background: rgba(27,40,56,0.08); color: var(--ink); }}
    .detail-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap: 10px; margin-bottom: 14px; }}
    .detail-stat {{ border: 1px solid var(--line); border-radius: 14px; padding: 12px; background: rgba(255,255,255,0.82); }}
    .detail-stat-label {{ text-transform: uppercase; letter-spacing: .08em; font-size: 11px; color: var(--muted); font-weight: 700; margin-bottom: 6px; }}
    .detail-stat-value {{ font-size: 20px; font-weight: 800; line-height: 1.1; }}
    .detail-narrative {{ border: 1px solid var(--line); border-radius: 16px; padding: 14px; background: rgba(255,255,255,0.86); line-height: 1.7; }}
    .detail-note, .empty {{ margin-top: 12px; color: var(--muted); line-height: 1.6; }}
    @media (max-width: 1220px) {{
      .metrics {{ grid-template-columns: repeat(3, minmax(0,1fr)); }}
      .layout {{ grid-template-columns: 1fr; }}
      .toolbar-grid {{ grid-template-columns: repeat(2, minmax(0,1fr)); }}
    }}
    @media (max-width: 760px) {{
      .page {{ width: min(100vw - 16px, 100%); padding-top: 10px; }}
      .hero, .toolbar, .panel, .metric {{ border-radius: 18px; padding: 15px; }}
      .metrics {{ grid-template-columns: repeat(2, minmax(0,1fr)); }}
      .toolbar-grid, .detail-grid {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <div class="page">
    <section class="hero">
      <div class="eyebrow">Analyst Dashboard</div>
      <h1>{escaped_title}</h1>
      <p>
        This dashboard turns the relaxed STGCN case-study output into a filterable analyst workspace.
        Use it to scan directional, weather-like, and demand-surge candidates, compare borough patterns,
        and drill into the exact narrative behind each flagged incident.
      </p>
      <div class="hero-meta">
        <div class="pill" id="generated-pill"></div>
        <div class="pill" id="coverage-pill"></div>
        <div class="pill">Attribution labels remain candidate signals until overlapping exogenous data is added.</div>
      </div>
    </section>

    <section class="metrics" id="metrics"></section>

    <section class="toolbar">
      <div class="toolbar-grid">
        <label>Search Cases<input id="search-input" type="search" placeholder="Road, borough, narrative, or segment id" /></label>
        <label>Borough<select id="borough-filter"></select></label>
        <label>Label<select id="label-filter"></select></label>
        <label>Split<select id="split-filter"></select></label>
        <label>Confidence<select id="confidence-filter"></select></label>
        <label>Severity<select id="severity-filter"></select></label>
      </div>
      <div class="toolbar-foot">
        <div id="result-count"></div>
        <button id="reset-button" type="button">Reset Filters</button>
      </div>
    </section>

    <section class="layout">
      <aside class="panel">
        <h2>Distributions</h2>
        <div class="panel-sub">Counts update with the current filter selection.</div>
        <h3 style="margin-top:14px;">By Label</h3>
        <div id="label-bars" class="stack"></div>
        <h3 style="margin-top:18px;">By Borough</h3>
        <div id="borough-bars" class="stack"></div>
      </aside>

      <main class="panel">
        <h2>Case Queue</h2>
        <div class="panel-sub">Select a row to open the narrative and evidence panel.</div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Time</th>
                <th>Route</th>
                <th>Label</th>
                <th>Borough</th>
                <th>Residual</th>
                <th>Z</th>
              </tr>
            </thead>
            <tbody id="case-table-body"></tbody>
          </table>
        </div>
      </main>

      <section class="panel">
        <h2>Case Detail</h2>
        <div class="panel-sub">Narrative, residual strength, and directional evidence.</div>
        <div id="case-detail" class="empty">Select a case from the queue to inspect it.</div>
      </section>
    </section>
  </div>

  <script id="dashboard-data" type="application/json">{payload_json}</script>
  <script>
    const payload = JSON.parse(document.getElementById("dashboard-data").textContent);
    const records = payload.records || [];
    const state = {{
      search: "",
      borough: "All",
      label: "All",
      split: "All",
      confidence: "All",
      severity: "All",
      selectedCaseId: records.length ? records[0].case_id : null,
    }};

    const els = {{
      metrics: document.getElementById("metrics"),
      resultCount: document.getElementById("result-count"),
      searchInput: document.getElementById("search-input"),
      boroughFilter: document.getElementById("borough-filter"),
      labelFilter: document.getElementById("label-filter"),
      splitFilter: document.getElementById("split-filter"),
      confidenceFilter: document.getElementById("confidence-filter"),
      severityFilter: document.getElementById("severity-filter"),
      resetButton: document.getElementById("reset-button"),
      labelBars: document.getElementById("label-bars"),
      boroughBars: document.getElementById("borough-bars"),
      caseTableBody: document.getElementById("case-table-body"),
      caseDetail: document.getElementById("case-detail"),
      generatedPill: document.getElementById("generated-pill"),
      coveragePill: document.getElementById("coverage-pill"),
    }};

    function fmtDate(value) {{
      if (!value) return "n/a";
      return new Date(value).toLocaleString(undefined, {{
        year: "numeric", month: "short", day: "2-digit", hour: "2-digit", minute: "2-digit"
      }});
    }}

    function fmtSigned(value) {{
      if (value === null || value === undefined || Number.isNaN(value)) return "n/a";
      return `${{value > 0 ? "+" : ""}}${{Number(value).toLocaleString(undefined, {{ minimumFractionDigits: 1, maximumFractionDigits: 1 }})}}`;
    }}

    function fmtNum(value, digits = 2) {{
      if (value === null || value === undefined || Number.isNaN(value)) return "n/a";
      return Number(value).toLocaleString(undefined, {{ minimumFractionDigits: digits, maximumFractionDigits: digits }});
    }}

    function setOptions(selectEl, values) {{
      const options = ["All"].concat(values || []);
      selectEl.innerHTML = options.map((value) => `<option value="${{value}}">${{value}}</option>`).join("");
    }}

    function initFilters() {{
      setOptions(els.boroughFilter, payload.filters.boroughs);
      setOptions(els.labelFilter, payload.filters.labels);
      setOptions(els.splitFilter, payload.filters.splits);
      setOptions(els.confidenceFilter, payload.filters.confidences);
      setOptions(els.severityFilter, payload.filters.severities);
      els.generatedPill.textContent = `Generated ${{fmtDate(payload.generated_at_utc)}}`;
      els.coveragePill.textContent = `Coverage ${{fmtDate(payload.summary.earliest_case_ts)}} to ${{fmtDate(payload.summary.latest_case_ts)}}`;
    }}

    function filteredRecords() {{
      const query = state.search.trim().toLowerCase();
      const rows = records.filter((row) => {{
        const haystack = [
          row.case_title, row.case_narrative, row.route_label, row.borough,
          row.attribution_label, String(row.segment_id)
        ].join(" ").toLowerCase();
        return (state.borough === "All" || row.borough === state.borough)
          && (state.label === "All" || row.attribution_label === state.label)
          && (state.split === "All" || row.split === state.split)
          && (state.confidence === "All" || row.attribution_confidence === state.confidence)
          && (state.severity === "All" || row.peak_anomaly_severity === state.severity)
          && (!query || haystack.includes(query));
      }});
      rows.sort((a, b) => (b.case_rank_score || 0) - (a.case_rank_score || 0));
      if (!rows.some((row) => row.case_id === state.selectedCaseId)) {{
        state.selectedCaseId = rows.length ? rows[0].case_id : null;
      }}
      return rows;
    }}

    function dist(rows, key, labelKey) {{
      const map = new Map();
      rows.forEach((row) => {{
        const label = row[key] || "Unknown";
        map.set(label, (map.get(label) || 0) + 1);
      }});
      return Array.from(map.entries())
        .map(([label, count]) => ({{ [labelKey]: label, count }}))
        .sort((a, b) => b.count - a.count || String(a[labelKey]).localeCompare(String(b[labelKey])));
    }}

    function renderBars(container, items, labelKey, cool) {{
      if (!items.length) {{
        container.innerHTML = `<div class="empty">No visible cases for this filter set.</div>`;
        return;
      }}
      const maxCount = Math.max(...items.map((item) => item.count), 1);
      container.innerHTML = items.slice(0, 8).map((item) => `
        <div class="dist-row">
          <div class="dist-meta"><span>${{item[labelKey]}}</span><strong>${{item.count}}</strong></div>
          <div class="track"><div class="fill ${{cool ? "cool" : ""}}" style="width:${{(item.count / maxCount) * 100}}%"></div></div>
        </div>
      `).join("");
    }}

    function renderMetrics(rows) {{
      const cards = [
        ["Visible Cases", rows.length],
        ["Directional", rows.filter((row) => row.attribution_label === "directional_candidate").length],
        ["Weather-Like", rows.filter((row) => row.attribution_label === "weather_like_candidate").length],
        ["Demand-Surge", rows.filter((row) => row.attribution_label === "demand_surge_candidate").length],
        ["High Confidence", rows.filter((row) => row.attribution_confidence === "high").length],
      ];
      els.metrics.innerHTML = cards.map(([label, value]) => `
        <article class="metric">
          <div class="metric-label">${{label}}</div>
          <div class="metric-value">${{value}}</div>
        </article>
      `).join("");
    }}

    function renderTable(rows) {{
      els.resultCount.textContent = `${{rows.length}} visible case${{rows.length === 1 ? "" : "s"}}`;
      if (!rows.length) {{
        els.caseTableBody.innerHTML = `<tr><td colspan="6"><div class="empty">No cases match the current filters.</div></td></tr>`;
        return;
      }}
      els.caseTableBody.innerHTML = rows.map((row) => `
        <tr data-case-id="${{row.case_id}}" class="${{row.case_id === state.selectedCaseId ? "active" : ""}}">
          <td>${{fmtDate(row.ts_hour)}}</td>
          <td><strong>${{row.route_label}}</strong><br /><span style="color:var(--muted)">${{row.case_title}}</span></td>
          <td>${{row.attribution_label}}</td>
          <td>${{row.borough}}</td>
          <td>${{fmtSigned(row.peak_residual)}}</td>
          <td>${{fmtNum(row.residual_robust_zscore, 2)}}</td>
        </tr>
      `).join("");
      els.caseTableBody.querySelectorAll("tr[data-case-id]").forEach((rowNode) => {{
        rowNode.addEventListener("click", () => {{
          state.selectedCaseId = rowNode.getAttribute("data-case-id");
          render();
        }});
      }});
    }}

    function renderDetail(rows) {{
      const row = rows.find((item) => item.case_id === state.selectedCaseId);
      if (!row) {{
        els.caseDetail.innerHTML = `<div class="empty">Select a case from the queue to inspect it.</div>`;
        return;
      }}
      els.caseDetail.innerHTML = `
        <h3 style="font-size:24px; line-height:1.15;">${{row.case_title}}</h3>
        <div class="tag-row">
          <span class="tag hot">${{row.attribution_label}}</span>
          <span class="tag cool">${{row.borough}}</span>
          <span class="tag ink">${{row.attribution_confidence}}</span>
          <span class="tag ink">${{row.peak_anomaly_severity}}</span>
        </div>
        <div class="detail-grid">
          <div class="detail-stat"><div class="detail-stat-label">Peak Residual</div><div class="detail-stat-value">${{fmtSigned(row.peak_residual)}}</div></div>
          <div class="detail-stat"><div class="detail-stat-label">Total Abs Residual</div><div class="detail-stat-value">${{fmtNum(row.total_abs_residual, 1)}}</div></div>
          <div class="detail-stat"><div class="detail-stat-label">Residual Z</div><div class="detail-stat-value">${{fmtNum(row.residual_robust_zscore, 2)}}</div></div>
          <div class="detail-stat"><div class="detail-stat-label">DFAI Z</div><div class="detail-stat-value">${{fmtNum(row.dfai_robust_zscore, 2)}}</div></div>
          <div class="detail-stat"><div class="detail-stat-label">DFAI</div><div class="detail-stat-value">${{fmtNum(row.dfai, 3)}}</div></div>
          <div class="detail-stat"><div class="detail-stat-label">Regime</div><div class="detail-stat-value">${{row.dfai_regime}}</div></div>
        </div>
        <div class="detail-narrative">${{row.case_narrative}}</div>
        <div class="detail-note">
          Timestamp: ${{fmtDate(row.ts_hour)}}<br />
          Route: ${{row.route_label}}<br />
          Directions involved: ${{row.directions_involved_text}}<br />
          Lead direction: ${{row.peak_direction}} (${{row.peak_anomaly_direction}})<br />
          Rank score: ${{fmtNum(row.case_rank_score, 2)}}
        </div>
      `;
    }}

    function render() {{
      const rows = filteredRecords();
      renderMetrics(rows);
      renderBars(els.labelBars, dist(rows, "attribution_label", "label"), "label", false);
      renderBars(els.boroughBars, dist(rows, "borough", "borough"), "borough", true);
      renderTable(rows);
      renderDetail(rows);
    }}

    function resetFilters() {{
      state.search = "";
      state.borough = "All";
      state.label = "All";
      state.split = "All";
      state.confidence = "All";
      state.severity = "All";
      els.searchInput.value = "";
      els.boroughFilter.value = "All";
      els.labelFilter.value = "All";
      els.splitFilter.value = "All";
      els.confidenceFilter.value = "All";
      els.severityFilter.value = "All";
      render();
    }}

    els.searchInput.addEventListener("input", (event) => {{ state.search = event.target.value || ""; render(); }});
    els.boroughFilter.addEventListener("change", (event) => {{ state.borough = event.target.value; render(); }});
    els.labelFilter.addEventListener("change", (event) => {{ state.label = event.target.value; render(); }});
    els.splitFilter.addEventListener("change", (event) => {{ state.split = event.target.value; render(); }});
    els.confidenceFilter.addEventListener("change", (event) => {{ state.confidence = event.target.value; render(); }});
    els.severityFilter.addEventListener("change", (event) => {{ state.severity = event.target.value; render(); }});
    els.resetButton.addEventListener("click", resetFilters);

    initFilters();
    render();
  </script>
</body>
</html>
"""
