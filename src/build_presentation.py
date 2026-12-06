"""
Generate a 12-slide 16:9 Presentation Deck (HTML + PDF) for Bangkok CCTV Image Analysis.
Reads real processed metrics, generates crisp inline SVG charts, embeds real CCTV
Low/Moderate/Peak validation images, and exports to:
  - slides/Bangkok_CCTV_Presentation.html
  - Bangkok_CCTV_Presentation.pdf
"""

from __future__ import annotations

import base64
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
SLIDES_DIR = ROOT_DIR / "slides"
SLIDES_DIR.mkdir(parents=True, exist_ok=True)


def img_to_data_uri(path: Path) -> str:
    if not path.exists():
        return ""
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def svg_line_chart(
    series_list: list[tuple[str, str, list[tuple[float, float]]]],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    width: int = 560,
    height: int = 270,
    x_label: str = "Hour of Day",
    y_label: str = "Traffic Index (0-100)",
) -> str:
    pad_l, pad_r, pad_t, pad_b = 52, 20, 26, 44
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    def sx(x: float) -> float:
        return pad_l + (x - x_min) / max(1e-6, (x_max - x_min)) * pw

    def sy(y: float) -> float:
        return pad_t + ph - (y - y_min) / max(1e-6, (y_max - y_min)) * ph

    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" height="100%" xmlns="http://www.w3.org/2000/svg">']
    # Grid lines
    for yv in np.linspace(y_min, y_max, 5):
        yy = sy(float(yv))
        parts.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{width - pad_r}" y2="{yy:.1f}" stroke="#334155" stroke-dasharray="3,3" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" fill="#94a3b8" font-size="11" text-anchor="end">{yv:.0f}</text>')

    for xv in range(int(x_min), int(x_max) + 1, 2):
        xx = sx(float(xv))
        parts.append(f'<text x="{xx:.1f}" y="{height - pad_b + 16}" fill="#94a3b8" font-size="10" text-anchor="middle">{xv:02d}</text>')

    # Axes labels
    parts.append(f'<text x="{pad_l + pw / 2:.1f}" y="{height - 6}" fill="#cbd5e1" font-size="11" text-anchor="middle">{x_label}</text>')
    parts.append(f'<text x="14" y="{pad_t + ph / 2:.1f}" fill="#cbd5e1" font-size="11" text-anchor="middle" transform="rotate(-90 14 {pad_t + ph / 2:.1f})">{y_label}</text>')

    # Series
    for name, color, pts in series_list:
        if not pts:
            continue
        d = " ".join(
            f"{'M' if i == 0 else 'L'} {sx(x):.1f},{sy(y):.1f}"
            for i, (x, y) in enumerate(pts)
        )
        parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.6" stroke-linejoin="round"/>')
        for x, y in pts:
            parts.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3" fill="{color}"/>')

    # Legend
    lx = pad_l
    for name, color, _ in series_list:
        parts.append(f'<rect x="{lx}" y="6" width="11" height="11" rx="2" fill="{color}"/>')
        parts.append(f'<text x="{lx + 15}" y="15" fill="#e2e8f0" font-size="11">{name}</text>')
        lx += max(115, len(name) * 6.8 + 26)

    parts.append("</svg>")
    return "\n".join(parts)


def svg_hbar_chart(
    items: list[tuple[str, float, str]],
    max_val: float,
    width: int = 520,
    height: int = 230,
    fmt: str = "{:.2f}",
) -> str:
    pad_l, pad_r, pad_t, pad_b = 175, 58, 12, 14
    pw = width - pad_l - pad_r
    n = max(1, len(items))
    row_h = (height - pad_t - pad_b) / n
    bar_h = min(24.0, row_h * 0.62)

    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" height="100%" xmlns="http://www.w3.org/2000/svg">']
    for i, (label, val, color) in enumerate(items):
        cy = pad_t + i * row_h + row_h / 2
        bw = max(2.0, (val / max(1e-6, max_val)) * pw)
        parts.append(f'<text x="{pad_l - 10}" y="{cy + 4:.1f}" fill="#e2e8f0" font-size="11.5" text-anchor="end">{label}</text>')
        parts.append(f'<rect x="{pad_l}" y="{cy - bar_h / 2:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" rx="4" fill="{color}"/>')
        parts.append(f'<text x="{pad_l + bw + 8:.1f}" y="{cy + 4:.1f}" fill="#f8fafc" font-size="11.5" font-weight="600">{fmt.format(val)}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_html() -> str:
    hourly = pd.read_csv(PROCESSED_DIR / "cctv_hourly_master.csv")
    cam = pd.read_csv(PROCESSED_DIR / "camera_clusters.csv")
    prof = pd.read_csv(PROCESSED_DIR / "cluster_profiles.csv")
    samples = pd.read_csv(PROCESSED_DIR / "cctv_sample_images.csv")
    feat_imp = pd.read_csv(PROCESSED_DIR / "feature_importance.csv")
    anomalies = pd.read_csv(PROCESSED_DIR / "traffic_anomalies.csv")
    cleansing = json.loads((PROCESSED_DIR / "cleansing_report.json").read_text(encoding="utf-8"))
    insights = json.loads((PROCESSED_DIR / "statistical_insights.json").read_text(encoding="utf-8"))
    model_metrics = json.loads((PROCESSED_DIR / "model_metrics.json").read_text(encoding="utf-8"))

    # Chart 1: Weekday vs Weekend 24h curve
    wk = hourly.groupby(["is_weekend", "hour"])["traffic_index"].mean().reset_index()
    wkdy_pts = [(float(r.hour), float(r.traffic_index)) for r in wk[wk["is_weekend"] == 0].itertuples()]
    wknd_pts = [(float(r.hour), float(r.traffic_index)) for r in wk[wk["is_weekend"] == 1].itertuples()]
    svg_wk = svg_line_chart(
        [("Weekday (Mon-Fri)", "#f97316", wkdy_pts), ("Weekend (Sat-Sun)", "#38bdf8", wknd_pts)],
        x_min=6, x_max=21, y_min=15, y_max=80, width=540, height=255,
    )

    # Chart 2: 4 K-Means Cluster Profiles (Weekday)
    prof_wk = prof[prof["is_weekend"] == 0]
    cluster_colors = {
        "High-Density CBD Core": "#ef4444",
        "Morning Commuter Corridor": "#f59e0b",
        "Evening & Commercial Arterial": "#38bdf8",
        "Balanced Urban Connector": "#10b981",
    }
    cluster_series = []
    for cname, color in cluster_colors.items():
        sub = prof_wk[prof_wk["cluster_name"] == cname].sort_values("hour")
        pts = [(float(r.hour), float(r.traffic_index)) for r in sub.itertuples()]
        short_name = cname.replace("High-Density ", "").replace(" & Commercial", "")
        cluster_series.append((short_name, color, pts))
    svg_clusters = svg_line_chart(cluster_series, x_min=6, x_max=21, y_min=10, y_max=85, width=560, height=255)

    # Chart 3: Air Quality Correlations (Lag +1h / Same-hour)
    aq = insights["air_quality_correlations"]
    svg_aq = svg_hbar_chart(
        [
            ("CO (Lag +1 hr)", aq["carbon_monoxide"]["lag1h_r"], "#f97316"),
            ("CO (Same Hour)", aq["carbon_monoxide"]["pearson_r"], "#fb923c"),
            ("NO₂ (Lag +1 hr)", aq["nitrogen_dioxide"]["lag1h_r"], "#38bdf8"),
            ("NO₂ (Same Hour)", aq["nitrogen_dioxide"]["pearson_r"], "#7dd3fc"),
            ("PM2.5 (Same Hour)", aq["pm2_5"]["pearson_r"], "#a78bfa"),
        ],
        max_val=0.65, width=500, height=215, fmt="r = +{:.3f}",
    )

    # Chart 4: Model R2 Comparison
    mm = model_metrics["models"]
    svg_models = svg_hbar_chart(
        [
            ("Random Forest (Best)", mm["Random Forest Regressor"]["r2"], "#10b981"),
            ("HistGradientBoosting", mm["HistGradientBoosting Regressor"]["r2"], "#38bdf8"),
            ("Ridge Linear Baseline", mm["Ridge Regression (Linear Baseline)"]["r2"], "#64748b"),
        ],
        max_val=0.55, width=500, height=160, fmt="R² = {:.3f}",
    )

    # Chart 5: Top 5 Feature Importances
    top_fi = feat_imp.head(5)
    fi_items = [
        (r.feature, max(0.0, float(r.importance_mean)), "#38bdf8" if i > 0 else "#f59e0b")
        for i, r in enumerate(top_fi.itertuples())
    ]
    svg_fi = svg_hbar_chart(fi_items, max_val=max(0.95, float(top_fi["importance_mean"].max()) * 1.08), width=500, height=185, fmt="{:.3f}")

    # Pick a high-contrast visual proof camera (e.g., Camera 123 or first available with all 3 images)
    vis_cam_id = 123
    vis_sub = samples[samples["camera_id"] == vis_cam_id]
    if len(vis_sub) < 3:
        vis_cam_id = int(samples["camera_id"].iloc[0])
        vis_sub = samples[samples["camera_id"] == vis_cam_id]
    vis_cam_name = str(cam[cam["camera_id"] == vis_cam_id]["location_clean"].iloc[0])

    vis_cards = []
    for label, badge_col in [("Low Traffic", "#10b981"), ("Moderate Traffic", "#f59e0b"), ("Peak Traffic", "#ef4444")]:
        row = vis_sub[vis_sub["sample_type"] == label].iloc[0]
        uri = img_to_data_uri(ROOT_DIR / row["rel_path"])
        vis_cards.append(f"""
        <div class="card" style="padding:12px;">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
            <span class="badge" style="background:{badge_col};">{label}</span>
            <span style="font-size:18px;font-weight:700;color:#f8fafc;">Index: {row['traffic_index']:.1f}</span>
          </div>
          <img src="{uri}" style="width:100%;border-radius:8px;border:1px solid #334155;" />
          <div style="font-size:11.5px;color:#94a3b8;margin-top:8px;">
            Timestamp: <b style="color:#e2e8f0;">{row['timestamp']}</b><br/>
            FG Occupancy: <b style="color:#e2e8f0;">{row['fg_occupancy']:.3f}</b> | Edge Density: <b style="color:#e2e8f0;">{row['edge_density']:.2f}</b>
          </div>
        </div>
        """)

    # Top 4 Anomalies HTML rows
    anom_rows = ""
    for r in anomalies.head(4).itertuples():
        anom_rows += f"""
        <tr>
          <td>{str(r.timestamp_hour)[:16]}</td>
          <td><b>#{r.camera_id}</b> {str(r.location_clean)[:34]}</td>
          <td style="color:#ef4444;font-weight:700;">{r.traffic_index:.1f}</td>
          <td>{r.expected_traffic:.1f}</td>
          <td>+{r.anomaly_z:.2f}σ</td>
          <td>{r.rain_category}</td>
        </tr>
        """

    html = f"""<!DOCTYPE html>
<html lang="th">
<head>
<meta charset="UTF-8" />
<title>Bangkok CCTV Traffic & Environmental Pulse — Presentation</title>
<style>
  @page {{
    size: 13.333in 7.5in;
    margin: 0;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: 'Segoe UI', 'Leelawadee UI', 'Tahoma', sans-serif;
    background: #0b1120;
    color: #f8fafc;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}
  .slide {{
    width: 13.333in;
    height: 7.5in;
    padding: 42px 54px 36px 54px;
    background: linear-gradient(135deg, #0f172a 0%, #111c33 60%, #0b1325 100%);
    position: relative;
    page-break-after: always;
    overflow: hidden;
    display: flex;
    flex-direction: column;
  }}
  .slide:last-child {{ page-break-after: auto; }}
  .slide-header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    border-bottom: 2px solid #1e293b;
    padding-bottom: 12px;
    margin-bottom: 22px;
  }}
  .slide-tag {{
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1.4px;
    text-transform: uppercase;
    color: #38bdf8;
    margin-bottom: 4px;
  }}
  h1 {{ font-size: 46px; line-height: 1.15; font-weight: 800; color: #ffffff; }}
  h2 {{ font-size: 30px; line-height: 1.2; font-weight: 700; color: #f8fafc; }}
  h3 {{ font-size: 17px; font-weight: 700; color: #38bdf8; margin-bottom: 8px; }}
  p, li {{ font-size: 15px; line-height: 1.5; color: #cbd5e1; }}
  ul {{ padding-left: 20px; }}
  li {{ margin-bottom: 7px; }}
  .grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 22px; flex: 1; }}
  .grid-3 {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 18px; }}
  .grid-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; }}
  .card {{
    background: rgba(30, 41, 59, 0.78);
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 18px 20px;
  }}
  .kpi-val {{ font-size: 34px; font-weight: 800; color: #38bdf8; line-height: 1.1; }}
  .kpi-lbl {{ font-size: 12.5px; color: #94a3b8; margin-top: 4px; text-transform: uppercase; letter-spacing: 0.6px; }}
  .badge {{
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
    color: #0f172a;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
  th {{
    text-align: left;
    padding: 9px 10px;
    background: #1e293b;
    color: #38bdf8;
    border-bottom: 2px solid #334155;
  }}
  td {{
    padding: 8px 10px;
    border-bottom: 1px solid #1e293b;
    color: #e2e8f0;
  }}
  .footer {{
    position: absolute;
    bottom: 16px;
    left: 54px;
    right: 54px;
    display: flex;
    justify-content: space-between;
    font-size: 11.5px;
    color: #64748b;
  }}
  .highlight {{ color: #f97316; font-weight: 700; }}
  .highlight-green {{ color: #10b981; font-weight: 700; }}
</style>
</head>
<body>

<!-- SLIDE 1: TITLE -->
<section class="slide" style="justify-content:center;background:radial-gradient(circle at 80% 25%, #1e3a5f 0%, #0f172a 55%, #070d19 100%);">
  <div style="max-width:960px;">
    <div class="slide-tag" style="font-size:14px;margin-bottom:14px;">2110403 DATA SCIENCE AND DATA ENGINEERING (DSDE-CEDT) • 2026/1</div>
    <h1 style="font-size:52px;margin-bottom:18px;">Bangkok CCTV Traffic &amp;<br/><span style="color:#38bdf8;">Environmental Pulse</span></h1>
    <p style="font-size:20px;color:#cbd5e1;max-width:820px;margin-bottom:36px;">
      End-to-End Computer Vision, Data Engineering, Spatio-Temporal Analytics &amp; BI Dashboard<br/>
      transforming <b>61,319 raw Bangkok traffic camera images</b> into actionable urban intelligence.
    </p>
    <div class="grid-4" style="max-width:920px;">
      <div class="card"><div class="kpi-val">61,319</div><div class="kpi-lbl">Raw CCTV Images</div></div>
      <div class="card"><div class="kpi-val">100</div><div class="kpi-lbl">BMA Camera Locations</div></div>
      <div class="card"><div class="kpi-val">4</div><div class="kpi-lbl">Scraped External Sources</div></div>
      <div class="card"><div class="kpi-val" style="color:#10b981;">98.2%</div><div class="kpi-lbl">Valid Data Retention</div></div>
    </div>
  </div>
  <div class="footer"><span>Bangkok CCTV Image Analysis Project</span><span>GitHub: github.com/pappkun/dsde-project</span></div>
</section>

<!-- SLIDE 2: OBJECTIVE & PROBLEM -->
<section class="slide">
  <div class="slide-header">
    <div><div class="slide-tag">01 • Motivation &amp; Objective</div><h2>Turning Messy Unstructured CCTV Images into Urban Insights</h2></div>
    <span class="badge" style="background:#38bdf8;">Overview</span>
  </div>
  <div class="grid-2">
    <div class="card">
      <h3>Real-World Challenges</h3>
      <ul>
        <li><b>Unstructured Data:</b> 61,319 raw JPEGs (352×288) across 100 BMA cameras over 7 days (Aug 25–31, 2026).</li>
        <li><b>Diverse Uncontrolled Conditions:</b> Every camera has a different angle, zoom level, road layout, and OSD timestamp bar.</li>
        <li><b>Lighting &amp; Weather Noise:</b> Day/night transitions, shadows, headlight glare, and wet-road reflections.</li>
        <li><b>Broken Feeds:</b> Corrupted files, blackouts, and frozen CCTV frames contaminate naive pipelines.</li>
      </ul>
    </div>
    <div class="card">
      <h3>Project Objectives (End-to-End Workflow)</h3>
      <ul>
        <li><b>Web Scraping (4 Sources):</b> Enrich CCTV data with hourly Weather, Air Quality, POIs, and Bangkok District demographics.</li>
        <li><b>Data Engineering:</b> Automate CV feature extraction, quality screening, and camera-level normalization into a 10,579 camera-hour panel.</li>
        <li><b>Data Science:</b> Discover camera archetypes (K-Means), quantify rain &amp; pollution impacts, forecast congestion, and detect anomalies.</li>
        <li><b>BI Dashboard:</b> Interactive 5-tab Streamlit + Plotly app with visual CCTV proof.</li>
      </ul>
    </div>
  </div>
  <div class="footer"><span>Bangkok CCTV Traffic &amp; Environmental Pulse</span><span>Slide 2 / 12</span></div>
</section>

<!-- SLIDE 3: EXTERNAL DATA SCRAPING -->
<section class="slide">
  <div class="slide-header">
    <div><div class="slide-tag">02 • Required Task: Additional Data Collection</div><h2>4 External Data Sources via APIs &amp; Web Scraping</h2></div>
    <span class="badge" style="background:#f59e0b;">Separate from DE</span>
  </div>
  <div class="card" style="margin-bottom:18px;">
    <table>
      <thead>
        <tr><th>#</th><th>External Data Source</th><th>Collection Method</th><th>Records</th><th>Analytical Value</th></tr>
      </thead>
      <tbody>
        <tr>
          <td><b>1</b></td><td><b>Open-Meteo Historical Weather</b></td><td>REST API (archive-api)</td><td>168 hourly rows<br/>(63 rainy hrs)</td>
          <td>Quantify rain-induced congestion lift &amp; wet-road glare spikes</td>
        </tr>
        <tr>
          <td><b>2</b></td><td><b>Open-Meteo Air Quality</b></td><td>REST API (air-quality-api)</td><td>168 hourly rows<br/>(PM2.5, NO₂, CO)</td>
          <td>Correlate traffic surges with urban exhaust accumulation (+1h lag)</td>
        </tr>
        <tr>
          <td><b>3</b></td><td><b>Wikidata Geospatial POIs</b></td><td>SPARQL Query API</td><td><b>367 POIs</b> (143 Transit, 125 Edu, 57 Hosp, 42 Malls)</td>
          <td>Haversine distance &amp; 1 km POI density around all 100 cameras</td>
        </tr>
        <tr>
          <td><b>4</b></td><td><b>Wikipedia Bangkok Districts</b></td><td>HTML Table Scraping</td><td><b>50 Districts</b><br/>(Pop &amp; Lat/Lon)</td>
          <td>Spatial district assignment &amp; urban population context</td>
        </tr>
      </tbody>
    </table>
  </div>
  <div class="grid-3">
    <div class="card"><div class="kpi-val" style="color:#f59e0b;">4 Sources</div><div class="kpi-lbl">Exceeds ≥ 3 API/Scraping Requirement</div></div>
    <div class="card"><div class="kpi-val">63 hrs</div><div class="kpi-lbl">Rainy Hours Captured (Aug 25–31)</div></div>
    <div class="card"><div class="kpi-val" style="color:#10b981;">367 POIs</div><div class="kpi-lbl">Geospatially Joined via Haversine</div></div>
  </div>
  <div class="footer"><span>Script: src/scrape_external_data.py</span><span>Slide 3 / 12</span></div>
</section>

<!-- SLIDE 4: ARCHITECTURE DIAGRAM -->
<section class="slide">
  <div class="slide-header">
    <div><div class="slide-tag">03 • System Architecture</div><h2>End-to-End Automated Pipeline (<code>python run_pipeline.py</code>)</h2></div>
    <span class="badge" style="background:#10b981;">End-to-End</span>
  </div>
  <div class="card" style="flex:1;display:flex;align-items:center;justify-content:center;padding:12px;">
    <svg viewBox="0 0 1120 420" width="100%" height="100%" xmlns="http://www.w3.org/2000/svg">
      <!-- Stage boxes -->
      <rect x="15" y="25" width="210" height="365" rx="12" fill="#1e293b" stroke="#f59e0b" stroke-width="2"/>
      <text x="120" y="54" fill="#f59e0b" font-size="14" font-weight="700" text-anchor="middle">STAGE 1: INGESTION</text>
      <rect x="30" y="74" width="180" height="58" rx="8" fill="#0f172a" stroke="#475569"/>
      <text x="120" y="99" fill="#f8fafc" font-size="12.5" font-weight="700" text-anchor="middle">61,319 Raw CCTV JPEGs</text>
      <text x="120" y="118" fill="#94a3b8" font-size="11" text-anchor="middle">100 Cameras × 7 Days</text>
      <rect x="30" y="148" width="180" height="52" rx="8" fill="#0f172a" stroke="#475569"/>
      <text x="120" y="171" fill="#f8fafc" font-size="12" font-weight="700" text-anchor="middle">Weather &amp; Air Quality</text>
      <text x="120" y="188" fill="#94a3b8" font-size="11" text-anchor="middle">Open-Meteo APIs (168h)</text>
      <rect x="30" y="216" width="180" height="52" rx="8" fill="#0f172a" stroke="#475569"/>
      <text x="120" y="239" fill="#f8fafc" font-size="12" font-weight="700" text-anchor="middle">367 Bangkok POIs</text>
      <text x="120" y="256" fill="#94a3b8" font-size="11" text-anchor="middle">Wikidata SPARQL API</text>
      <rect x="30" y="284" width="180" height="52" rx="8" fill="#0f172a" stroke="#475569"/>
      <text x="120" y="307" fill="#f8fafc" font-size="12" font-weight="700" text-anchor="middle">50 Bangkok Districts</text>
      <text x="120" y="324" fill="#94a3b8" font-size="11" text-anchor="middle">Wikipedia HTML Scrape</text>

      <!-- Arrow 1->2 -->
      <line x1="225" y1="205" x2="270" y2="205" stroke="#38bdf8" stroke-width="3"/>
      <polygon points="270,198 284,205 270,212" fill="#38bdf8"/>

      <!-- Stage 2-3: Data Engineering -->
      <rect x="285" y="25" width="245" height="365" rx="12" fill="#1e293b" stroke="#38bdf8" stroke-width="2"/>
      <text x="407" y="54" fill="#38bdf8" font-size="14" font-weight="700" text-anchor="middle">COMPONENT 1: DATA ENG</text>
      <rect x="302" y="74" width="211" height="82" rx="8" fill="#0f172a" stroke="#475569"/>
      <text x="407" y="98" fill="#f8fafc" font-size="12.5" font-weight="700" text-anchor="middle">Parallel CV Extraction</text>
      <text x="407" y="117" fill="#94a3b8" font-size="11" text-anchor="middle">8-Core • Road ROI Crop</text>
      <text x="407" y="134" fill="#94a3b8" font-size="11" text-anchor="middle">4-Regime Median BG Sub</text>
      <rect x="302" y="172" width="211" height="82" rx="8" fill="#0f172a" stroke="#475569"/>
      <text x="407" y="196" fill="#f8fafc" font-size="12.5" font-weight="700" text-anchor="middle">Quality Screening</text>
      <text x="407" y="215" fill="#f97316" font-size="11" text-anchor="middle">Removed: 504 Corrupted</text>
      <text x="407" y="232" fill="#f97316" font-size="11" text-anchor="middle">6 Blackout • 585 Frozen</text>
      <rect x="302" y="270" width="211" height="96" rx="8" fill="#0f172a" stroke="#475569"/>
      <text x="407" y="295" fill="#f8fafc" font-size="12.5" font-weight="700" text-anchor="middle">Normalization &amp; Joins</text>
      <text x="407" y="314" fill="#94a3b8" font-size="11" text-anchor="middle">Per-Camera Traffic Index (0-100)</text>
      <text x="407" y="331" fill="#94a3b8" font-size="11" text-anchor="middle">Haversine POI + Hourly Joins</text>
      <text x="407" y="350" fill="#10b981" font-size="11.5" font-weight="700" text-anchor="middle">→ 10,579 Camera-Hours</text>

      <!-- Arrow 2->3 -->
      <line x1="530" y1="205" x2="575" y2="205" stroke="#a78bfa" stroke-width="3"/>
      <polygon points="575,198 589,205 575,212" fill="#a78bfa"/>

      <!-- Stage 4: Data Science -->
      <rect x="590" y="25" width="240" height="365" rx="12" fill="#1e293b" stroke="#a78bfa" stroke-width="2"/>
      <text x="710" y="54" fill="#a78bfa" font-size="14" font-weight="700" text-anchor="middle">COMPONENT 2: DATA SCI</text>
      <rect x="606" y="74" width="208" height="62" rx="8" fill="#0f172a" stroke="#475569"/>
      <text x="710" y="99" fill="#f8fafc" font-size="12.5" font-weight="700" text-anchor="middle">K-Means + PCA Clustering</text>
      <text x="710" y="118" fill="#94a3b8" font-size="11" text-anchor="middle">4 Camera Archetypes (48-dim)</text>
      <rect x="606" y="150" width="208" height="62" rx="8" fill="#0f172a" stroke="#475569"/>
      <text x="710" y="175" fill="#f8fafc" font-size="12.5" font-weight="700" text-anchor="middle">Statistical Testing</text>
      <text x="710" y="194" fill="#94a3b8" font-size="11" text-anchor="middle">Rain Welch t-test &amp; AQ Lag Corr</text>
      <rect x="606" y="226" width="208" height="62" rx="8" fill="#0f172a" stroke="#475569"/>
      <text x="710" y="251" fill="#f8fafc" font-size="12.5" font-weight="700" text-anchor="middle">ML Traffic Forecasting</text>
      <text x="710" y="270" fill="#10b981" font-size="11" font-weight="700" text-anchor="middle">Random Forest R² = 0.477</text>
      <rect x="606" y="302" width="208" height="62" rx="8" fill="#0f172a" stroke="#475569"/>
      <text x="710" y="327" fill="#f8fafc" font-size="12.5" font-weight="700" text-anchor="middle">Anomaly Detection</text>
      <text x="710" y="346" fill="#f97316" font-size="11" text-anchor="middle">51 Spikes Flagged (Z ≥ 2.0)</text>

      <!-- Arrow 3->4 -->
      <line x1="830" y1="205" x2="875" y2="205" stroke="#10b981" stroke-width="3"/>
      <polygon points="875,198 889,205 875,212" fill="#10b981"/>

      <!-- Stage 5: BI & Insights -->
      <rect x="890" y="25" width="215" height="365" rx="12" fill="#1e293b" stroke="#10b981" stroke-width="2"/>
      <text x="997" y="54" fill="#10b981" font-size="14" font-weight="700" text-anchor="middle">COMP 3 &amp; 4: BI + INSIGHTS</text>
      <rect x="906" y="84" width="183" height="120" rx="8" fill="#0f172a" stroke="#475569"/>
      <text x="997" y="110" fill="#f8fafc" font-size="13" font-weight="700" text-anchor="middle">Streamlit + Plotly</text>
      <text x="997" y="130" fill="#94a3b8" font-size="11" text-anchor="middle">5-Tab Interactive Dashboard</text>
      <text x="997" y="149" fill="#94a3b8" font-size="11" text-anchor="middle">• Live Map Slider (0-23h)</text>
      <text x="997" y="166" fill="#94a3b8" font-size="11" text-anchor="middle">• Weather &amp; AQ Pulse</text>
      <text x="997" y="183" fill="#94a3b8" font-size="11" text-anchor="middle">• Visual CCTV Proof</text>
      <rect x="906" y="226" width="183" height="130" rx="8" fill="#0f172a" stroke="#10b981"/>
      <text x="997" y="253" fill="#10b981" font-size="13" font-weight="700" text-anchor="middle">Actionable Outcomes</text>
      <text x="997" y="275" fill="#e2e8f0" font-size="11" text-anchor="middle">• Proactive Rain Signals</text>
      <text x="997" y="295" fill="#e2e8f0" font-size="11" text-anchor="middle">• 1h AQ Early Warning</text>
      <text x="997" y="315" fill="#e2e8f0" font-size="11" text-anchor="middle">• Auto CCTV Maintenance</text>
      <text x="997" y="335" fill="#e2e8f0" font-size="11" text-anchor="middle">  Alerting</text>
    </svg>
  </div>
  <div class="footer"><span>Orchestrator: run_pipeline.py</span><span>Slide 4 / 12</span></div>
</section>

<!-- SLIDE 5: COMPONENT 1 DATA ENGINEERING -->
<section class="slide">
  <div class="slide-header">
    <div><div class="slide-tag">04 • Component 1: Data Engineering</div><h2>Computer Vision Feature Extraction &amp; Automated Quality Cleansing</h2></div>
    <span class="badge" style="background:#38bdf8;">61,319 Images</span>
  </div>
  <div class="grid-2">
    <div class="card">
      <h3>CV Feature Extraction Design (CPU-Efficient)</h3>
      <ul>
        <li><b>Parallel Processing:</b> Processed all 100 cameras (61,319 images) across 8 CPU cores in ~6.5 minutes.</li>
        <li><b>Road ROI Cropping:</b> Strips top 12% (sky/trees) and bottom 10% (camera OSD timestamps).</li>
        <li><b>4-Regime Median Background Modeling:</b> Builds empty-road templates per camera for <i>Morning, Midday, Evening, Night</i> to isolate vehicles cleanly despite lighting changes.</li>
        <li><b>Camera-Level Normalization (0–100):</b> Robust 2nd–98th percentile scaling combines <code>50% fg_occupancy + 25% fg_intensity + 25% delta_edge_energy</code> so every camera angle is comparable.</li>
      </ul>
    </div>
    <div class="card">
      <h3>Automated Data Quality Audit</h3>
      <table style="margin-bottom:14px;">
        <thead><tr><th>Quality Check</th><th>Count</th><th>Share</th></tr></thead>
        <tbody>
          <tr><td>Total Raw Images</td><td><b>{cleansing['raw_images_total']:,}</b></td><td>100.00%</td></tr>
          <tr><td>Corrupted JPEGs (&lt;1.5 KB / decode fail)</td><td class="highlight">{cleansing['corrupted_removed']:,}</td><td>0.82%</td></tr>
          <tr><td>Blackout Feeds (dark / occluded)</td><td class="highlight">{cleansing['blackout_removed']:,}</td><td>0.01%</td></tr>
          <tr><td>Frozen Streams (frame diff &lt; 0.75)</td><td class="highlight">{cleansing['frozen_removed']:,}</td><td>0.95%</td></tr>
          <tr><td><b>Valid Retained Images</b></td><td class="highlight-green">{cleansing['valid_images_retained']:,}</td><td class="highlight-green">{cleansing['retention_rate_pct']}%</td></tr>
        </tbody>
      </table>
      <p style="font-size:13.5px;color:#94a3b8;">
        Aggregated into <b style="color:#f8fafc;">{cleansing['hourly_panel_rows']:,} camera-hour records</b> enriched with Weather, Air Quality, 367 POIs, and 50 Bangkok Districts.
      </p>
    </div>
  </div>
  <div class="footer"><span>Scripts: src/extract_image_features.py &amp; src/clean_and_integrate.py</span><span>Slide 5 / 12</span></div>
</section>

<!-- SLIDE 6: VISUAL PROOF -->
<section class="slide">
  <div class="slide-header">
    <div><div class="slide-tag">05 • Computer Vision Validation</div><h2>Visual Proof: Raw CCTV Frames vs. Computed Traffic Index</h2></div>
    <span class="badge" style="background:#10b981;">Camera #{vis_cam_id}</span>
  </div>
  <p style="margin-bottom:14px;color:#cbd5e1;">
    Location: <b style="color:#ffffff;">{vis_cam_name}</b> — Demonstrating that our background-subtraction Traffic Index accurately tracks real vehicle density.
  </p>
  <div class="grid-3" style="flex:1;align-items:start;">
    {''.join(vis_cards)}
  </div>
  <div class="footer"><span>Interactive selector for all 100 cameras available in Dashboard Tab 5</span><span>Slide 6 / 12</span></div>
</section>

<!-- SLIDE 7: TEMPORAL & CLUSTERING -->
<section class="slide">
  <div class="slide-header">
    <div><div class="slide-tag">06 • Component 2: Spatio-Temporal Patterns</div><h2>24-Hour Rhythm &amp; 4 K-Means Camera Archetypes</h2></div>
    <span class="badge" style="background:#a78bfa;">Clustering</span>
  </div>
  <div class="grid-2">
    <div class="card">
      <h3>Weekday vs. Weekend Traffic Curve</h3>
      <div style="height:245px;">{svg_wk}</div>
      <p style="font-size:13.5px;margin-top:6px;">
        Peak at <b style="color:#f97316;">19:00 (73.2)</b> • Quietest at <b>06:00 (21.4)</b>.<br/>
        Weekdays average <b style="color:#38bdf8;">+3.74 pts (+11.7%)</b> higher than weekends (<i>p</i> &lt; 0.0001).
      </p>
    </div>
    <div class="card">
      <h3>4 K-Means Camera Archetypes (48-dim Profile)</h3>
      <div style="height:245px;">{svg_clusters}</div>
      <p style="font-size:13.5px;margin-top:6px;">
        <b>CBD Core (10):</b> Highest sustained load (45.7 avg, 60.7 eve).<br/>
        <b>Evening Commercial (39):</b> Highest transit density (<b>2.31 BTS/MRT</b> within 1 km).
      </p>
    </div>
  </div>
  <div class="footer"><span>Script: src/analyze_and_model.py</span><span>Slide 7 / 12</span></div>
</section>

<!-- SLIDE 8: RAIN & AIR QUALITY -->
<section class="slide">
  <div class="slide-header">
    <div><div class="slide-tag">07 • Component 2: Environmental Impact</div><h2>Rain Amplifies Congestion (+13.4%) &amp; Traffic Drives Air Pollution</h2></div>
    <span class="badge" style="background:#f97316;">p &lt; 0.0001</span>
  </div>
  <div class="grid-2">
    <div class="card">
      <h3>Rainfall Impact (5,157 Rainy Camera-Hours)</h3>
      <div class="grid-2" style="gap:12px;margin:14px 0;">
        <div class="card" style="background:#0f172a;padding:14px;">
          <div class="kpi-val" style="color:#94a3b8;">32.50</div><div class="kpi-lbl">Dry Mean Index</div>
        </div>
        <div class="card" style="background:#0f172a;padding:14px;border-color:#f97316;">
          <div class="kpi-val" style="color:#f97316;">36.85</div><div class="kpi-lbl">Rain Mean (+13.4%)</div>
        </div>
      </div>
      <ul>
        <li><b>Statistically Significant:</b> Welch <i>t</i> = 11.49, <i>p</i> &lt; 0.0001; Mann-Whitney <i>p</i> &lt; 0.0001.</li>
        <li><b>Rush Hour Impact:</b> Traffic jumps from <b>39.61 → 44.31 (+4.70 pts)</b> during rain.</li>
        <li><b>Wet-Road Glare:</b> CCTV specular glare ratio increases <b>+8.2%</b> when raining (matching real-world camera reflection artifacts).</li>
      </ul>
    </div>
    <div class="card">
      <h3>Citywide Traffic vs. Air Quality Correlation</h3>
      <div style="height:220px;margin-top:8px;">{svg_aq}</div>
      <p style="font-size:14px;margin-top:10px;">
        <b style="color:#f97316;">Key Discovery:</b> Exhaust pollutants <b>CO (r = +0.561)</b> and <b>NO₂ (r = +0.505)</b> peak strongest <b>1 hour after</b> CCTV traffic surges — enabling CCTV-based air quality early warnings!
      </p>
    </div>
  </div>
  <div class="footer"><span>External Sources: Open-Meteo Weather &amp; Air Quality APIs</span><span>Slide 8 / 12</span></div>
</section>

<!-- SLIDE 9: PREDICTIVE MODELING -->
<section class="slide">
  <div class="slide-header">
    <div><div class="slide-tag">08 • Component 2: Predictive Modeling</div><h2>Forecasting Hourly Traffic Congestion (Strict Temporal Split)</h2></div>
    <span class="badge" style="background:#10b981;">R² = 0.477</span>
  </div>
  <div class="grid-2">
    <div class="card">
      <h3>Model Comparison (Test: Aug 30–31, 3,082 rows)</h3>
      <div style="height:165px;margin-bottom:10px;">{svg_models}</div>
      <table>
        <thead><tr><th>Model</th><th>MAE</th><th>RMSE</th><th>R²</th></tr></thead>
        <tbody>
          <tr><td><b>Random Forest Regressor</b></td><td class="highlight-green">12.14</td><td class="highlight-green">15.34</td><td class="highlight-green">0.477</td></tr>
          <tr><td>HistGradientBoosting</td><td>12.41</td><td>15.68</td><td>0.453</td></tr>
          <tr><td>Ridge Linear Baseline</td><td>15.38</td><td>21.05</td><td>0.015</td></tr>
        </tbody>
      </table>
    </div>
    <div class="card">
      <h3>Top Feature Importances (Permutation)</h3>
      <div style="height:190px;margin-bottom:10px;">{svg_fi}</div>
      <ul>
        <li><b>Zero Data Leakage:</b> Camera-hour baselines computed strictly on training days (Aug 25–29).</li>
        <li><b>Non-Linear Advantage:</b> Tree ensembles drastically outperform linear Ridge (R² 0.477 vs. 0.015) by capturing rush-hour × weather interactions.</li>
      </ul>
    </div>
  </div>
  <div class="footer"><span>Train: Aug 25–29 (5,094 rows) • Test: Aug 30–31 (3,082 rows)</span><span>Slide 9 / 12</span></div>
</section>

<!-- SLIDE 10: ANOMALY DETECTION & HEALTH -->
<section class="slide">
  <div class="slide-header">
    <div><div class="slide-tag">09 • Component 2: Operations &amp; Monitoring</div><h2>Traffic Anomaly Detection (51 Spikes) &amp; Camera Health</h2></div>
    <span class="badge" style="background:#ef4444;color:#fff;">Z ≥ 2.0</span>
  </div>
  <div class="card" style="margin-bottom:18px;">
    <h3>Top Detected Congestion Anomalies (Actual vs. Expected Camera-Hour Baseline)</h3>
    <table>
      <thead><tr><th>Timestamp</th><th>Camera Location</th><th>Actual</th><th>Expected</th><th>Severity</th><th>Weather</th></tr></thead>
      <tbody>{anom_rows}</tbody>
    </table>
  </div>
  <div class="grid-2" style="flex:0;">
    <div class="card">
      <h3>Case Study: Silom–Naradhiwas (#604)</h3>
      <p>On Mon Aug 31 (19:00–20:00) during Light Rain, traffic surged to <b>92.6</b> and <b>75.6</b> vs. expected <b>39.1</b> (+2.25σ) — demonstrating real-time incident detection potential.</p>
    </div>
    <div class="card">
      <h3>Automated CCTV Health Monitoring</h3>
      <p>Our pipeline automatically flags cameras with high frozen/corrupted frame counts (<b>1,095 bad frames</b> caught across the week), enabling proactive BMA maintenance.</p>
    </div>
  </div>
  <div class="footer"><span>Output: data/processed/traffic_anomalies.csv</span><span>Slide 10 / 12</span></div>
</section>

<!-- SLIDE 11: BI DASHBOARD DEMO -->
<section class="slide">
  <div class="slide-header">
    <div><div class="slide-tag">10 • Component 3: BI Dashboard</div><h2>Live Demo: 5-Tab Interactive Streamlit + Plotly Dashboard</h2></div>
    <span class="badge" style="background:#38bdf8;">streamlit run app.py</span>
  </div>
  <div class="grid-3" style="margin-bottom:18px;">
    <div class="card">
      <h3>1. Spatial Map &amp; Overview</h3>
      <p>Interactive OpenStreetMap of 100 Bangkok cameras with <b>00:00–23:00 hour slider</b>, zone ranking, and cluster coloring.</p>
    </div>
    <div class="card">
      <h3>2. Weather &amp; Air Quality</h3>
      <p>Weekday vs. Weekend curves, 7×24h heatmap, rain impact bars, and dual-axis <b>Traffic vs. CO / NO₂ / PM2.5</b> chart.</p>
    </div>
    <div class="card">
      <h3>3. Archetypes &amp; POIs</h3>
      <p>K-Means cluster signatures, 2D PCA scatter, 1 km POI density bars, and top 12 Bangkok districts from Wikipedia.</p>
    </div>
  </div>
  <div class="grid-2" style="flex:0;">
    <div class="card">
      <h3>4. Forecast &amp; Anomaly Monitor</h3>
      <p>Inspect Actual vs. Predicted curves per camera, permutation feature importance, 51 flagged congestion anomalies, and camera outage table.</p>
    </div>
    <div class="card" style="border-color:#10b981;">
      <h3 style="color:#10b981;">5. CCTV Visual Proof Inspector</h3>
      <p>Select any of the 100 cameras to visually verify <b>Low, Moderate, and Peak Traffic</b> raw images side-by-side with their Traffic Index.</p>
    </div>
  </div>
  <div class="footer"><span>Live Demo Walkthrough (5 minutes in video)</span><span>Slide 11 / 12</span></div>
</section>

<!-- SLIDE 12: INSIGHTS & WRAP-UP -->
<section class="slide">
  <div class="slide-header">
    <div><div class="slide-tag">11 • Component 4: Insights &amp; Impact</div><h2>Actionable Urban Recommendations &amp; Future Work</h2></div>
    <span class="badge" style="background:#10b981;">Conclusion</span>
  </div>
  <div class="grid-2">
    <div class="card">
      <h3>Actionable Insights for Bangkok (BMA)</h3>
      <ul>
        <li><b>Rain-Adaptive Signal Control:</b> Rain triggers an immediate <b class="highlight">+13.4% congestion surge</b> — pre-adjusting traffic lights in <i>CBD Core</i> &amp; <i>Thonburi</i> (highest zone avg: 36.7) using rain forecasts can mitigate bottlenecks.</li>
        <li><b>1-Hour Air Quality Early Warning:</b> Real-time CCTV congestion predicts <b>CO (r = 0.56)</b> and <b>NO₂ (r = 0.50)</b> spikes ~1 hour ahead.</li>
        <li><b>Automated Camera Maintenance:</b> Continuous frozen/corrupted frame monitoring detects faulty BMA feeds automatically.</li>
      </ul>
    </div>
    <div class="card">
      <h3>Limitations &amp; Future Extensions</h3>
      <ul>
        <li><b>7-Day Window:</b> Extending collection across months would capture seasonal monsoon and holiday effects.</li>
        <li><b>Vehicle Class Detection:</b> Upgrading CPU background subtraction to GPU-accelerated <b>YOLOv8n</b> enables separating cars, motorcycles, buses, and trucks.</li>
        <li><b>Live Streaming:</b> Connecting directly to BMA live camera endpoints for real-time 1-hour congestion alerts.</li>
      </ul>
      <div style="margin-top:18px;padding:12px;background:#0f172a;border-radius:8px;border:1px solid #38bdf8;text-align:center;">
        <b style="color:#38bdf8;">Thank You!</b> • Full Code &amp; Dashboard: <code>github.com/pappkun/dsde-project</code>
      </div>
    </div>
  </div>
  <div class="footer"><span>Bangkok CCTV Traffic &amp; Environmental Pulse • 2110403 DSDE-CEDT</span><span>Slide 12 / 12</span></div>
</section>

</body>
</html>
"""
    return html


def export_pdf_via_playwright(html_path: Path, pdf_path: Path) -> bool:
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1280, "height": 720})
            page.goto(html_path.resolve().as_uri(), wait_until="networkidle")
            page.pdf(
                path=str(pdf_path),
                width="13.333in",
                height="7.5in",
                print_background=True,
                margin={"top": "0", "right": "0", "bottom": "0", "left": "0"},
            )
            browser.close()
        return True
    except Exception as exc:
        print(f"Playwright PDF export failed: {exc}")
        return False


def export_pdf_via_edge(html_path: Path, pdf_path: Path) -> bool:
    candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    ]
    exe = next((c for c in candidates if c.exists()), None)
    if not exe:
        return False
    cmd = [
        str(exe),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path.resolve()}",
        html_path.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    return res.returncode == 0 and pdf_path.exists() and pdf_path.stat().st_size > 10000


def main() -> None:
    html = build_html()
    html_path = SLIDES_DIR / "Bangkok_CCTV_Presentation.html"
    pdf_path = ROOT_DIR / "Bangkok_CCTV_Presentation.pdf"
    html_path.write_text(html, encoding="utf-8")
    print(f"Saved HTML slides to {html_path}")

    ok = export_pdf_via_edge(html_path, pdf_path)
    if not ok:
        ok = export_pdf_via_playwright(html_path, pdf_path)

    if ok:
        print(f"Successfully exported 12-slide PDF to {pdf_path} ({pdf_path.stat().st_size:,} bytes)")
    else:
        print("PDF export failed; open slides/Bangkok_CCTV_Presentation.html in Chrome/Edge and Print -> Save as PDF.")
        sys.exit(1)


if __name__ == "__main__":
    main()
