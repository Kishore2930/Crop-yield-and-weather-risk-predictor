"""Builds a self-contained, offline-ready interactive India map dashboard (HTML/CSS/JS/SVG)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build_map_dashboard(
    districts_payload: list[dict[str, Any]],
    summary_stats: dict[str, Any],
    out_path: str | Path,
) -> Path:
    data_json = json.dumps(districts_payload)
    stats_json = json.dumps(summary_stats)

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>AgriClimate India — Crop Yield & Weather-Risk Dashboard</title>
<style>
  :root {{
    --bg:#0b1220; --panel:#121b2e; --panel2:#17223a; --line:#243352;
    --text:#eaf1ff; --muted:#95a6c7; --accent:#2dd4bf;
    --low:#22c55e; --mod:#f59e0b; --high:#f97316; --sev:#ef4444; --blue:#38bdf8;
  }}
  * {{ box-sizing:border-box; margin:0; padding:0; }}
  body {{ background:var(--bg); color:var(--text); font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif; padding:20px; }}
  .wrap {{ max-width:1280px; margin:0 auto; }}
  header {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px; margin-bottom:16px; }}
  h1 {{ font-size:22px; letter-spacing:-0.02em; }}
  .subtitle {{ color:var(--muted); font-size:12.5px; margin-top:2px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:12px; margin-bottom:16px; }}
  .kpi {{ background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:14px; }}
  .kpi .lbl {{ color:var(--muted); font-size:11px; text-transform:uppercase; letter-spacing:0.06em; }}
  .kpi .val {{ font-size:24px; font-weight:700; margin-top:4px; color:var(--accent); }}
  .controls {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-bottom:14px; }}
  button.tab {{ background:var(--panel); color:var(--muted); border:1px solid var(--line); border-radius:8px; padding:7px 14px; cursor:pointer; font-weight:600; font-size:12.5px; }}
  button.tab.active {{ background:#0f766e; color:#fff; border-color:#14b8a6; }}
  select {{ background:var(--panel); color:var(--text); border:1px solid var(--line); border-radius:8px; padding:7px 10px; font-size:12.5px; }}
  .main {{ display:grid; grid-template-columns:1.1fr 0.9fr; gap:16px; }}
  @media (max-width:960px) {{ .main {{ grid-template-columns:1fr; }} }}
  .card {{ background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:16px; }}
  .map-box {{ background:#0d1526; border:1px solid var(--line); border-radius:10px; position:relative; overflow:hidden; }}
  svg#india-map {{ width:100%; height:auto; display:block; }}
  .marker {{ cursor:pointer; transition:r .15s ease, opacity .15s ease; }}
  .marker:hover {{ stroke:#fff; stroke-width:2.5; }}
  .legend {{ display:flex; gap:14px; flex-wrap:wrap; margin-top:10px; font-size:12px; color:var(--muted); }}
  .dot {{ display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:5px; vertical-align:middle; }}
  .detail-head {{ display:flex; justify-content:space-between; align-items:flex-start; gap:8px; margin-bottom:12px; }}
  .pill {{ display:inline-block; padding:3px 9px; border-radius:999px; font-size:11px; font-weight:700; text-transform:uppercase; }}
  .pill-Low {{ background:#113022; color:#4ade80; }}
  .pill-Moderate {{ background:#33270d; color:#fbbf24; }}
  .pill-High {{ background:#3a1f0e; color:#fb923c; }}
  .pill-Severe {{ background:#3a1216; color:#f87171; }}
  .mini-grid {{ display:grid; grid-template-columns:repeat(2,1fr); gap:10px; margin-bottom:12px; }}
  .mini {{ background:var(--panel2); border:1px solid var(--line); border-radius:10px; padding:10px; }}
  .mini .k {{ color:var(--muted); font-size:11px; }}
  .mini .v {{ font-size:18px; font-weight:700; margin-top:2px; }}
  .advisory {{ background:#0f1d35; border-left:3px solid var(--accent); padding:10px 12px; border-radius:6px; font-size:12.5px; color:#d8e6ff; margin-top:10px; }}
  .chart-title {{ font-size:12px; color:var(--muted); margin:12px 0 6px; font-weight:600; text-transform:uppercase; letter-spacing:0.05em; }}
  .soil-row {{ display:flex; justify-content:space-between; font-size:12.5px; padding:6px 0; border-bottom:1px solid var(--line); }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>AgriClimate India</h1>
      <div class="subtitle">Sentinel-2 Vegetation Indices · Rainfall Anomalies · Soil Health · 2025 Yield &amp; Weather-Risk Map (Simulated Demo Dataset)</div>
    </div>
    <div style="font-size:12px;color:var(--muted);" id="model-badge"></div>
  </header>

  <div class="kpis" id="kpis"></div>

  <div class="controls">
    <button class="tab active" data-mode="drought" onclick="setMode('drought', this)">Drought Risk</button>
    <button class="tab" data-mode="flood" onclick="setMode('flood', this)">Flood Risk</button>
    <button class="tab" data-mode="yield" onclick="setMode('yield', this)">Yield Anomaly</button>
    <select id="state-filter" onchange="renderMap()">
      <option value="ALL">All States</option>
    </select>
  </div>

  <div class="main">
    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
        <strong id="map-heading">2025 District Drought Risk Map</strong>
        <span style="font-size:11.5px;color:var(--muted);">Click any district marker</span>
      </div>
      <div class="map-box">
        <svg id="india-map" viewBox="0 0 560 620" xmlns="http://www.w3.org/2000/svg">
          <!-- Simplified stylized India geographic outline (lon 68..97, lat 7..36) -->
          <path d="M 190 42 L 245 38 L 285 75 L 265 110 L 300 135 L 348 165 L 385 190 L 420 185 L 455 155 L 498 165 L 515 205 L 478 245 L 442 265 L 415 245 L 395 275 L 360 305 L 325 335 L 292 382 L 258 430 L 236 490 L 214 555 L 188 575 L 166 530 L 146 470 L 130 405 L 122 335 L 106 290 L 72 268 L 80 228 L 116 205 L 128 158 L 154 125 L 168 85 Z"
                fill="#142038" stroke="#31466e" stroke-width="2" />
          <g id="grid-lines" opacity="0.22"></g>
          <g id="district-markers"></g>
        </svg>
      </div>
      <div class="legend" id="legend"></div>
    </div>

    <div class="card" id="inspector">
      <div class="detail-head">
        <div>
          <h2 id="d-name" style="font-size:20px;">Select a district</h2>
          <div id="d-meta" class="subtitle"></div>
        </div>
        <span id="d-badge" class="pill pill-Low">—</span>
      </div>

      <div class="mini-grid" id="d-metrics"></div>

      <div class="chart-title">Sentinel-2 NDVI &amp; Monthly Rainfall (2025)</div>
      <svg id="ts-chart" viewBox="0 0 460 170" style="width:100%;height:auto;background:#0d1526;border:1px solid var(--line);border-radius:8px;"></svg>

      <div class="chart-title">Soil Profile</div>
      <div id="d-soil"></div>

      <div class="advisory" id="d-advisory"></div>
    </div>
  </div>
</div>

<script>
const DISTRICTS = {data_json};
const STATS = {stats_json};
let mode = 'drought';
let selectedDistrict = DISTRICTS[0].district;

// Linear lat/lon projection into SVG viewBox (560x620)
function proj(lat, lon) {{
  const x = 62 + ((lon - 68) / (96 - 68)) * 455;
  const y = 578 - ((lat - 7.5) / (35.5 - 7.5)) * 525;
  return [x, y];
}}

function colorFor(d) {{
  if (mode === 'drought') {{
    const s = d.drought_risk_score;
    return s >= 68 ? '#ef4444' : s >= 48 ? '#f97316' : s >= 28 ? '#f59e0b' : '#22c55e';
  }}
  if (mode === 'flood') {{
    const s = d.flood_risk_score;
    return s >= 68 ? '#ef4444' : s >= 48 ? '#38bdf8' : s >= 28 ? '#60a5fa' : '#22c55e';
  }}
  const ratio = d.predicted_yield_ratio;
  return ratio >= 1.03 ? '#22c55e' : ratio >= 0.94 ? '#f59e0b' : '#ef4444';
}}

function init() {{
  document.getElementById('model-badge').textContent =
    `GBRT Yield Model · 2025 Test R² = ${{STATS.gbrt_r2}} · RMSE = ${{STATS.gbrt_rmse}}`;

  document.getElementById('kpis').innerHTML = [
    ['Districts Tracked', STATS.n_districts],
    ['High/Severe Drought', STATS.high_drought_count],
    ['High/Severe Flood', STATS.high_flood_count],
    ['Avg Yield Ratio (2025)', STATS.avg_yield_ratio.toFixed(2) + '×'],
  ].map(([k,v]) => `<div class="kpi"><div class="lbl">${{k}}</div><div class="val">${{v}}</div></div>`).join('');

  const states = [...new Set(DISTRICTS.map(d => d.state))].sort();
  const sel = document.getElementById('state-filter');
  states.forEach(s => {{
    const o = document.createElement('option');
    o.value = s; o.textContent = s; sel.appendChild(o);
  }});

  renderMap();
  selectDistrict(selectedDistrict);
}}

function setMode(m, btn) {{
  mode = m;
  document.querySelectorAll('button.tab').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById('map-heading').textContent =
    m === 'drought' ? '2025 District Drought Risk Map' :
    m === 'flood' ? '2025 District Flood Risk Map' : '2025 Predicted Yield Anomaly Map';
  renderMap();
}}

function renderMap() {{
  const stateFilter = document.getElementById('state-filter').value;
  const g = document.getElementById('district-markers');
  g.innerHTML = '';

  const filtered = stateFilter === 'ALL' ? DISTRICTS : DISTRICTS.filter(d => d.state === stateFilter);
  filtered.forEach(d => {{
    const [x, y] = proj(d.lat, d.lon);
    const isSel = d.district === selectedDistrict;
    const c = colorFor(d);
    const r = isSel ? 12 : 8.5;

    const circle = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
    circle.setAttribute('cx', x.toFixed(1));
    circle.setAttribute('cy', y.toFixed(1));
    circle.setAttribute('r', r);
    circle.setAttribute('fill', c);
    circle.setAttribute('stroke', isSel ? '#ffffff' : '#0b1220');
    circle.setAttribute('stroke-width', isSel ? '2.5' : '1.5');
    circle.setAttribute('class', 'marker');
    circle.onclick = () => selectDistrict(d.district);
    g.appendChild(circle);

    const lbl = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    lbl.setAttribute('x', (x + 11).toFixed(1));
    lbl.setAttribute('y', (y + 3).toFixed(1));
    lbl.setAttribute('fill', isSel ? '#ffffff' : '#b8c7e0');
    lbl.setAttribute('font-size', isSel ? '11.5' : '9.5');
    lbl.setAttribute('font-weight', isSel ? '700' : '500');
    lbl.textContent = d.district;
    g.appendChild(lbl);
  }});

  const leg = document.getElementById('legend');
  if (mode === 'yield') {{
    leg.innerHTML = `<span><span class="dot" style="background:#22c55e"></span>Above Normal (≥1.03×)</span>
      <span><span class="dot" style="background:#f59e0b"></span>Near Normal (0.94–1.03×)</span>
      <span><span class="dot" style="background:#ef4444"></span>Below Normal (&lt;0.94×)</span>`;
  }} else if (mode === 'flood') {{
    leg.innerHTML = `<span><span class="dot" style="background:#22c55e"></span>Low (&lt;28)</span>
      <span><span class="dot" style="background:#60a5fa"></span>Moderate (28–47)</span>
      <span><span class="dot" style="background:#38bdf8"></span>High (48–67)</span>
      <span><span class="dot" style="background:#ef4444"></span>Severe (≥68)</span>`;
  }} else {{
    leg.innerHTML = `<span><span class="dot" style="background:#22c55e"></span>Low (&lt;28)</span>
      <span><span class="dot" style="background:#f59e0b"></span>Moderate (28–47)</span>
      <span><span class="dot" style="background:#f97316"></span>High (48–67)</span>
      <span><span class="dot" style="background:#ef4444"></span>Severe (≥68)</span>`;
  }}
}}

function selectDistrict(name) {{
  selectedDistrict = name;
  const d = DISTRICTS.find(x => x.district === name);
  if (!d) return;
  document.getElementById('d-name').textContent = `${{d.district}}, ${{d.state}}`;
  document.getElementById('d-meta').textContent = `Primary Crop: ${{d.crop}} · Coords: ${{d.lat.toFixed(2)}}°N, ${{d.lon.toFixed(2)}}°E`;

  const topTier = d.drought_risk_score >= d.flood_risk_score ? d.drought_tier : d.flood_tier;
  const badge = document.getElementById('d-badge');
  badge.textContent = (d.drought_risk_score >= d.flood_risk_score ? 'Drought: ' : 'Flood: ') + topTier;
  badge.className = `pill pill-${{topTier}}`;

  document.getElementById('d-metrics').innerHTML = `
    <div class="mini"><div class="k">Predicted 2025 Yield</div><div class="v" style="color:#2dd4bf">${{d.predicted_yield_t_ha}} t/ha</div><div class="k">Actual: ${{d.actual_yield_t_ha}} · Base: ${{d.base_yield_t_ha}}</div></div>
    <div class="mini"><div class="k">Rainfall Anomaly</div><div class="v" style="color:${{d.rainfall_anomaly_pct < 0 ? '#fb923c' : '#38bdf8'}}">${{d.rainfall_anomaly_pct > 0 ? '+' : ''}}${{d.rainfall_anomaly_pct}}%</div><div class="k">Total: ${{d.total_rainfall_mm}} mm</div></div>
    <div class="mini"><div class="k">Drought Risk Score</div><div class="v" style="color:#f59e0b">${{d.drought_risk_score}} / 100</div><div class="k">Dry spells: ${{d.dry_spell_days}} days</div></div>
    <div class="mini"><div class="k">Flood Risk Score</div><div class="v" style="color:#38bdf8">${{d.flood_risk_score}} / 100</div><div class="k">Peak month: ${{d.max_monthly_rain_mm}} mm</div></div>
  `;

  document.getElementById('d-soil').innerHTML = `
    <div class="soil-row"><span>Soil Type</span><strong>${{d.soil_type}}</strong></div>
    <div class="soil-row"><span>Soil Health Index</span><strong>${{d.soil_health_index}} / 100</strong></div>
    <div class="soil-row"><span>pH / Organic Carbon</span><strong>${{d.soil_ph}} · ${{d.organic_carbon_pct}}%</strong></div>
    <div class="soil-row"><span>Nitrogen / Mean Moisture</span><strong>${{d.nitrogen_kg_ha}} kg/ha · ${{d.mean_soil_moisture_pct}}%</strong></div>
  `;
  document.getElementById('d-advisory').innerHTML = `<strong>Agronomy Advisory:</strong> ${{d.advisory}}`;

  // Draw monthly NDVI + Rainfall SVG chart
  const svg = document.getElementById('ts-chart');
  const maxRain = Math.max(100, ...d.monthly_rain);
  const bars = d.monthly_rain.map((r, i) => {{
    const bx = 28 + i * 35;
    const bh = (r / maxRain) * 105;
    return `<rect x="${{bx}}" y="${{140 - bh}}" width="18" height="${{bh}}" fill="#1e3a5f" rx="2" />`;
  }}).join('');
  const pts = d.monthly_ndvi.map((v, i) => `${{37 + i * 35}},${{140 - v * 125}}`).join(' ');
  const months = ['J','F','M','A','M','J','J','A','S','O','N','D'];
  const xlbls = months.map((m,i) => `<text x="${{37 + i*35}}" y="158" fill="#95a6c7" font-size="10" text-anchor="middle">${{m}}</text>`).join('');
  svg.innerHTML = `${{bars}}
    <polyline fill="none" stroke="#2dd4bf" stroke-width="2.4" points="${{pts}}" />
    ${{d.monthly_ndvi.map((v,i) => `<circle cx="${{37+i*35}}" cy="${{140-v*125}}" r="3" fill="#2dd4bf" />`).join('')}}
    ${{xlbls}}
    <text x="12" y="16" fill="#2dd4bf" font-size="10">● NDVI</text>
    <text x="64" y="16" fill="#60a5fa" font-size="10">■ Rainfall (mm)</text>`;
  renderMap();
}}

init();
</script>
</body>
</html>
"""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
