"""
Stage 5: Interactive BI Dashboard - Bangkok CCTV Traffic & Environmental Pulse
Run with: streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
RAW_EXT_DIR = ROOT_DIR / "data" / "raw" / "external"

st.set_page_config(
    page_title="Bangkok CCTV Traffic & Mobility Pulse",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle custom CSS for clean KPI cards and headers
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background-color: rgba(28, 35, 51, 0.06);
        border: 1px solid rgba(128, 128, 128, 0.22);
        padding: 12px 16px;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_all_data() -> dict:
    hourly = pd.read_csv(PROCESSED_DIR / "cctv_hourly_master.csv", parse_dates=["timestamp_hour"])
    cam = pd.read_csv(PROCESSED_DIR / "camera_clusters.csv")
    cluster_prof = pd.read_csv(PROCESSED_DIR / "cluster_profiles.csv")
    samples = pd.read_csv(PROCESSED_DIR / "cctv_sample_images.csv")
    feat_imp = pd.read_csv(PROCESSED_DIR / "feature_importance.csv")
    preds = pd.read_csv(PROCESSED_DIR / "model_predictions.csv", parse_dates=["timestamp_hour"])
    anomalies = pd.read_csv(PROCESSED_DIR / "traffic_anomalies.csv", parse_dates=["timestamp_hour"])
    districts = pd.read_csv(RAW_EXT_DIR / "bangkok_districts_scraped.csv")
    cleansing = json.loads((PROCESSED_DIR / "cleansing_report.json").read_text(encoding="utf-8"))
    insights = json.loads((PROCESSED_DIR / "statistical_insights.json").read_text(encoding="utf-8"))
    model_metrics = json.loads((PROCESSED_DIR / "model_metrics.json").read_text(encoding="utf-8"))
    return {
        "hourly": hourly,
        "cam": cam,
        "cluster_prof": cluster_prof,
        "samples": samples,
        "feat_imp": feat_imp,
        "preds": preds,
        "anomalies": anomalies,
        "districts": districts,
        "cleansing": cleansing,
        "insights": insights,
        "model_metrics": model_metrics,
    }


def main() -> None:
    if not (PROCESSED_DIR / "cctv_hourly_master.csv").exists():
        st.error("Processed data not found. Please run `python run_pipeline.py` first.")
        st.stop()

    data = load_all_data()
    hourly: pd.DataFrame = data["hourly"]
    cam: pd.DataFrame = data["cam"]
    cluster_prof: pd.DataFrame = data["cluster_prof"]
    samples: pd.DataFrame = data["samples"]
    feat_imp: pd.DataFrame = data["feat_imp"]
    preds: pd.DataFrame = data["preds"]
    anomalies: pd.DataFrame = data["anomalies"]
    districts: pd.DataFrame = data["districts"]
    cleansing: dict = data["cleansing"]
    insights: dict = data["insights"]
    model_metrics: dict = data["model_metrics"]

    # Sidebar Filters
    st.sidebar.title("Bangkok CCTV Analytics")
    st.sidebar.caption("2110403 DSDE-CEDT Project (2026/1)")
    st.sidebar.markdown("---")

    zones = ["All Zones"] + sorted(cam["urban_zone"].dropna().unique().tolist())
    sel_zone = st.sidebar.selectbox("Urban Zone Filter", zones)

    day_type = st.sidebar.radio("Day Type", ["All Days", "Weekday (Mon–Fri)", "Weekend (Sat–Sun)"])

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        f"""
        **Dataset Scope**
        - **Cameras:** {cleansing['cameras_count']} BMA locations
        - **Raw Images:** {cleansing['raw_images_total']:,}
        - **Valid Retained:** {cleansing['valid_images_retained']:,} ({cleansing['retention_rate_pct']}%)
        - **Period:** Aug 25 – Aug 31, 2026
        - **External Sources:** 4 (Weather, Air Quality, Wikidata POIs, Wikipedia Districts)
        """
    )

    # Apply sidebar filters
    f_hourly = hourly.copy()
    f_cam = cam.copy()
    if sel_zone != "All Zones":
        f_hourly = f_hourly[f_hourly["urban_zone"] == sel_zone]
        f_cam = f_cam[f_cam["urban_zone"] == sel_zone]
    if day_type == "Weekday (Mon–Fri)":
        f_hourly = f_hourly[f_hourly["is_weekend"] == 0]
    elif day_type == "Weekend (Sat–Sun)":
        f_hourly = f_hourly[f_hourly["is_weekend"] == 1]

    # Header
    st.title("Bangkok CCTV Traffic & Environmental Pulse")
    st.caption(
        "End-to-End Computer Vision, Data Engineering & Spatio-Temporal Analytics across 100 Bangkok Traffic Cameras (61,319 raw images)"
    )

    # Executive KPI Row
    best_model_name = model_metrics["best_model"]
    best_r2 = model_metrics["models"][best_model_name]["r2"]
    rain_diff = insights["rain_impact"]["diff_points"]
    peak_hr = insights["overall"]["peak_hour"]

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Raw CCTV Images", f"{cleansing['raw_images_total']:,}", f"{cleansing['retention_rate_pct']}% valid")
    k2.metric("Mean Traffic Index", f"{f_hourly['traffic_index'].mean():.1f} / 100", f"Peak @ {peak_hr:02d}:00")
    k3.metric("Rain Traffic Lift", f"{rain_diff:+.2f} pts", f"p = {insights['rain_impact']['welch_p_value']:.4f}")
    k4.metric("Best Forecast R²", f"{best_r2:.3f}", f"MAE {model_metrics['models'][best_model_name]['mae']:.2f}")
    k5.metric("Anomalies Flagged", f"{len(anomalies)}", "Z-score >= 2.0")

    tabs = st.tabs([
        "Spatial Map & Overview",
        "Temporal, Weather & Air Quality",
        "Camera Archetypes & POIs",
        "Predictive Model & Anomalies",
        "CCTV Visual Proof",
    ])

    # ==================== TAB 1: SPATIAL MAP & OVERVIEW ====================
    with tabs[0]:
        c_left, c_right = st.columns([2.2, 1.0])
        with c_left:
            st.subheader("Interactive Bangkok Traffic Map")
            ctrl1, ctrl2 = st.columns([2, 1])
            min_hr, max_hr = int(hourly["hour"].min()), int(hourly["hour"].max())
            sel_hour = ctrl1.slider(
                f"Select Hour of Day ({min_hr:02d}:00 – {max_hr:02d}:00)",
                min_hr,
                max_hr,
                19,
                format="%02d:00",
            )
            color_mode = ctrl2.selectbox("Color Markers By", ["Traffic Index", "Cluster Archetype", "Urban Zone"])

            map_df = (
                f_hourly[f_hourly["hour"] == sel_hour]
                .groupby("camera_id", as_index=False)
                .agg(traffic_index=("traffic_index", "mean"), glare_ratio=("glare_ratio", "mean"))
                .merge(f_cam, on="camera_id", how="inner")
            )

            if color_mode == "Traffic Index":
                fig_map = px.scatter_map(
                    map_df,
                    lat="latitude",
                    lon="longitude",
                    color="traffic_index",
                    size="traffic_index",
                    size_max=18,
                    color_continuous_scale="RdYlGn_r",
                    range_color=[15, 85],
                    hover_name="location_clean",
                    hover_data={
                        "camera_id": True,
                        "urban_zone": True,
                        "cluster_name": True,
                        "traffic_index": ":.1f",
                        "dist_nearest_transit_km": ":.2f",
                        "total_poi_1km": True,
                        "latitude": False,
                        "longitude": False,
                    },
                    zoom=11.3,
                    center={"lat": 13.7563, "lon": 100.5300},
                    height=520,
                )
            else:
                col_key = "cluster_name" if color_mode == "Cluster Archetype" else "urban_zone"
                fig_map = px.scatter_map(
                    map_df,
                    lat="latitude",
                    lon="longitude",
                    color=col_key,
                    size="traffic_index",
                    size_max=17,
                    hover_name="location_clean",
                    hover_data={
                        "camera_id": True,
                        "traffic_index": ":.1f",
                        "dist_nearest_transit_km": ":.2f",
                        "latitude": False,
                        "longitude": False,
                    },
                    zoom=11.3,
                    center={"lat": 13.7563, "lon": 100.5300},
                    height=520,
                )
            fig_map.update_layout(map_style="open-street-map", margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig_map, use_container_width=True)

        with c_right:
            st.subheader("Zone Congestion Ranking")
            zone_stats = (
                hourly.groupby("urban_zone", as_index=False)
                .agg(mean_traffic=("traffic_index", "mean"), cameras=("camera_id", "nunique"))
                .sort_values("mean_traffic", ascending=True)
            )
            fig_z = px.bar(
                zone_stats,
                x="mean_traffic",
                y="urban_zone",
                orientation="h",
                color="mean_traffic",
                color_continuous_scale="OrRd",
                text=zone_stats["mean_traffic"].round(1),
                labels={"mean_traffic": "Avg Traffic Index", "urban_zone": ""},
                height=310,
            )
            fig_z.update_layout(showlegend=False, coloraxis_showscale=False, margin=dict(l=0, r=10, t=10, b=10))
            st.plotly_chart(fig_z, use_container_width=True)

            st.subheader("Top 5 Busiest Cameras")
            top5 = f_cam.sort_values("mean_traffic", ascending=False)[
                ["camera_id", "location_clean", "mean_traffic", "peak_hour"]
            ].head(5)
            top5.columns = ["ID", "Location", "Avg Index", "Peak Hr"]
            st.dataframe(top5, hide_index=True, use_container_width=True)

    # ==================== TAB 2: TEMPORAL, WEATHER & AIR QUALITY ====================
    with tabs[1]:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("24-Hour Weekday vs. Weekend Traffic Curve")
            wk_curve = (
                hourly.groupby(["is_weekend", "hour"], as_index=False)["traffic_index"].mean()
            )
            wk_curve["Day Type"] = wk_curve["is_weekend"].map({0: "Weekday (Mon–Fri)", 1: "Weekend (Sat–Sun)"})
            fig_wk = px.line(
                wk_curve,
                x="hour",
                y="traffic_index",
                color="Day Type",
                markers=True,
                labels={"hour": "Hour of Day", "traffic_index": "Mean Traffic Index (0–100)"},
                height=360,
            )
            fig_wk.update_xaxes(dtick=2)
            st.plotly_chart(fig_wk, use_container_width=True)

        with col2:
            st.subheader("7-Day × 24-Hour Citywide Traffic Heatmap")
            hm = f_hourly.pivot_table(index="date", columns="hour", values="traffic_index", aggfunc="mean")
            fig_hm = px.imshow(
                hm,
                color_continuous_scale="YlOrRd",
                aspect="auto",
                labels=dict(x="Hour of Day", y="Date", color="Traffic Index"),
                height=360,
            )
            st.plotly_chart(fig_hm, use_container_width=True)

        st.markdown("---")
        w1, w2 = st.columns([1.0, 1.5])
        with w1:
            st.subheader("Rain Impact on Traffic & Wet-Road Glare")
            rain_grp = (
                f_hourly.groupby("rain_category", as_index=False)
                .agg(
                    mean_traffic=("traffic_index", "mean"),
                    mean_glare=("glare_ratio", "mean"),
                    hours=("timestamp_hour", "nunique"),
                )
            )
            cat_order = ["Dry", "Light Rain", "Moderate Rain", "Heavy Rain"]
            rain_grp["rain_category"] = pd.Categorical(rain_grp["rain_category"], categories=cat_order, ordered=True)
            rain_grp = rain_grp.sort_values("rain_category")

            fig_rain = px.bar(
                rain_grp,
                x="rain_category",
                y="mean_traffic",
                color="mean_traffic",
                color_continuous_scale="Blues",
                text=rain_grp["mean_traffic"].round(1),
                labels={"rain_category": "Rainfall Category", "mean_traffic": "Mean Traffic Index"},
                height=340,
            )
            fig_rain.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_rain, use_container_width=True)
            st.info(
                f"**Statistical Test (Rain vs Dry):** Dry = {insights['rain_impact']['dry_mean']:.2f}, "
                f"Rain = {insights['rain_impact']['rain_mean']:.2f} "
                f"(Welch p = {insights['rain_impact']['welch_p_value']:.4f}). "
                f"Wet-road glare ratio: Dry {insights['rain_impact']['glare_dry_mean']:.4f} vs Rain {insights['rain_impact']['glare_rain_mean']:.4f}."
            )

        with w2:
            st.subheader("Citywide Traffic vs. Air Quality (PM2.5 & NO₂)")
            aq_metric = st.selectbox(
                "Select Air Pollutant",
                ["nitrogen_dioxide", "pm2_5", "carbon_monoxide", "us_aqi"],
                format_func=lambda x: {
                    "nitrogen_dioxide": "NO₂ (µg/m³)",
                    "pm2_5": "PM2.5 (µg/m³)",
                    "carbon_monoxide": "CO (µg/m³)",
                    "us_aqi": "US AQI",
                }[x],
            )
            city_ts = (
                f_hourly.groupby("timestamp_hour", as_index=False)
                .agg(traffic_index=("traffic_index", "mean"), pollutant=(aq_metric, "mean"), rain=("rain", "mean"))
            )
            fig_aq = make_subplots(specs=[[{"secondary_y": True}]])
            fig_aq.add_trace(
                go.Scatter(x=city_ts["timestamp_hour"], y=city_ts["traffic_index"], name="Traffic Index", line=dict(color="#EF553B", width=2)),
                secondary_y=False,
            )
            fig_aq.add_trace(
                go.Scatter(x=city_ts["timestamp_hour"], y=city_ts["pollutant"], name=aq_metric, line=dict(color="#636EFA", width=2, dash="dot")),
                secondary_y=True,
            )
            fig_aq.update_layout(height=340, margin=dict(l=0, r=0, t=20, b=0), legend=dict(orientation="h", y=1.12))
            fig_aq.update_yaxes(title_text="Traffic Index", secondary_y=False)
            fig_aq.update_yaxes(title_text=aq_metric, secondary_y=True)
            st.plotly_chart(fig_aq, use_container_width=True)

            corr_info = insights["air_quality_correlations"].get(aq_metric, {})
            if corr_info:
                st.caption(
                    f"Pearson r (same-hour): **{corr_info['pearson_r']:+.3f}** (p={corr_info['p_value']:.4f}) | "
                    f"Lag +1h correlation (Traffic → AQ): **{corr_info['lag1h_r']:+.3f}**"
                )

    # ==================== TAB 3: CAMERA ARCHETYPES & POIS ====================
    with tabs[2]:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("K-Means Camera Archetype Profiles (Weekday)")
            prof_wk = cluster_prof[cluster_prof["is_weekend"] == 0]
            fig_cp = px.line(
                prof_wk,
                x="hour",
                y="traffic_index",
                color="cluster_name",
                markers=True,
                labels={"hour": "Hour of Day", "traffic_index": "Mean Traffic Index", "cluster_name": "Archetype"},
                height=380,
            )
            fig_cp.update_xaxes(dtick=2)
            st.plotly_chart(fig_cp, use_container_width=True)

        with c2:
            st.subheader("2D PCA Projection of 100 CCTV Cameras")
            fig_pca = px.scatter(
                cam,
                x="pca_1",
                y="pca_2",
                color="cluster_name",
                size="mean_traffic",
                hover_name="location_clean",
                hover_data=["camera_id", "urban_zone", "mean_traffic", "total_poi_1km"],
                labels={"pca_1": "PCA Component 1", "pca_2": "PCA Component 2", "cluster_name": "Archetype"},
                height=380,
            )
            st.plotly_chart(fig_pca, use_container_width=True)

        st.markdown("---")
        p1, p2 = st.columns(2)
        with p1:
            st.subheader("POI Density (1 km Radius) by Camera Archetype")
            poi_summary = (
                cam.groupby("cluster_name", as_index=False)
                .agg(
                    Transit=("transit_count_1km", "mean"),
                    Education=("education_count_1km", "mean"),
                    Malls=("mall_count_1km", "mean"),
                    Hospitals=("hospital_count_1km", "mean"),
                )
                .melt(id_vars="cluster_name", var_name="POI Type", value_name="Avg Count within 1km")
            )
            fig_poi = px.bar(
                poi_summary,
                x="cluster_name",
                y="Avg Count within 1km",
                color="POI Type",
                barmode="group",
                height=340,
            )
            st.plotly_chart(fig_poi, use_container_width=True)

        with p2:
            st.subheader("Scraped Context: Top 12 Most Populated Bangkok Districts (Wikipedia)")
            if len(districts) > 0:
                top_dist = districts.sort_values("population", ascending=False).head(12)
                fig_d = px.bar(
                    top_dist.iloc[::-1],
                    x="population",
                    y="district_en",
                    orientation="h",
                    color="population",
                    color_continuous_scale="Viridis",
                    labels={"population": "Population", "district_en": ""},
                    height=340,
                )
                fig_d.update_layout(coloraxis_showscale=False)
                st.plotly_chart(fig_d, use_container_width=True)
            else:
                st.warning("District table empty.")

    # ==================== TAB 4: PREDICTIVE MODEL & ANOMALIES ====================
    with tabs[3]:
        m1, m2 = st.columns([1.0, 1.3])
        with m1:
            st.subheader("Forecasting Model Comparison (Held-Out Aug 30–31)")
            m_rows = [
                {"Model": k, "MAE": v["mae"], "RMSE": v["rmse"], "R²": v["r2"]}
                for k, v in model_metrics["models"].items()
            ]
            m_df = pd.DataFrame(m_rows).sort_values("R²", ascending=False)
            st.dataframe(m_df, hide_index=True, use_container_width=True)

            st.subheader("Top Feature Importances (Permutation)")
            fig_fi = px.bar(
                feat_imp.head(10).iloc[::-1],
                x="importance_mean",
                y="feature",
                orientation="h",
                color="importance_mean",
                color_continuous_scale="Teal",
                labels={"importance_mean": "R² Drop when Permuted", "feature": ""},
                height=310,
            )
            fig_fi.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig_fi, use_container_width=True)

        with m2:
            st.subheader("Actual vs. Predicted Traffic (Test Set)")
            cam_opts = ["Citywide Average"] + [
                f"{int(r.camera_id)} - {r.location_clean}"
                for r in cam.sort_values("camera_id").itertuples()
            ]
            sel_pred_cam = st.selectbox("Inspect Forecast For", cam_opts)
            if sel_pred_cam == "Citywide Average":
                p_ts = preds.groupby("timestamp_hour", as_index=False)[["traffic_index", "predicted_traffic"]].mean()
            else:
                cid = int(sel_pred_cam.split(" - ")[0])
                p_ts = preds[preds["camera_id"] == cid].sort_values("timestamp_hour")

            fig_pr = go.Figure()
            fig_pr.add_trace(go.Scatter(x=p_ts["timestamp_hour"], y=p_ts["traffic_index"], name="Actual Traffic", line=dict(color="#EF553B", width=2.5)))
            fig_pr.add_trace(go.Scatter(x=p_ts["timestamp_hour"], y=p_ts["predicted_traffic"], name="Predicted Traffic", line=dict(color="#00CC96", width=2, dash="dash")))
            fig_pr.update_layout(height=360, margin=dict(l=0, r=0, t=15, b=0), yaxis_title="Traffic Index (0–100)")
            st.plotly_chart(fig_pr, use_container_width=True)

        st.markdown("---")
        a1, a2 = st.columns([1.4, 1.0])
        with a1:
            st.subheader("Detected Traffic Anomalies & Congestion Spikes (Z >= 2.0)")
            st.dataframe(
                anomalies[["timestamp_hour", "camera_id", "location_clean", "traffic_index", "expected_traffic", "anomaly_z", "rain_category"]].head(20),
                hide_index=True,
                use_container_width=True,
            )
        with a2:
            st.subheader("CCTV Camera Health Monitor (Lowest Valid Rates)")
            health_tbl = cam.sort_values("valid_rate_pct")[
                ["camera_id", "location_clean", "valid_rate_pct", "blackout_frames", "frozen_frames"]
            ].head(12)
            st.dataframe(health_tbl, hide_index=True, use_container_width=True)

    # ==================== TAB 5: CCTV VISUAL PROOF ====================
    with tabs[4]:
        st.subheader("Visual Validation: Raw CCTV Images vs. Computed Traffic Index")
        st.caption(
            "Select any Bangkok camera to inspect actual raw CCTV frames at Low, Moderate, and Peak Traffic Index values."
        )
        cam_list = [
            f"{int(r.camera_id)} — {r.location_clean} ({r.urban_zone})"
            for r in cam.sort_values("camera_id").itertuples()
        ]
        sel_vis = st.selectbox("Select CCTV Camera", cam_list)
        vis_cam_id = int(sel_vis.split(" — ")[0])
        cam_samples = samples[samples["camera_id"] == vis_cam_id]

        cols = st.columns(3)
        for col_ui, label in zip(cols, ["Low Traffic", "Moderate Traffic", "Peak Traffic"]):
            row = cam_samples[cam_samples["sample_type"] == label]
            if len(row) == 0:
                continue
            r = row.iloc[0]
            img_path = ROOT_DIR / r["rel_path"]
            with col_ui:
                st.markdown(f"#### {label}")
                if img_path.exists():
                    st.image(str(img_path), use_container_width=True)
                st.metric("Traffic Index", f"{r['traffic_index']:.1f} / 100")
                st.caption(f"Timestamp: `{r['timestamp']}`  \nFG Occupancy: `{r['fg_occupancy']:.3f}` | Edge Density: `{r['edge_density']:.2f}`")


if __name__ == "__main__":
    main()
