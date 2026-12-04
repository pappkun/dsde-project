"""
Stage 3: Data Engineering - Cleansing, Normalization, Spatial/Temporal Enrichment & Integration
Transforms raw CCTV image features + 4 external scraped datasets into clean analytical tables:
  - data/processed/cctv_hourly_master.csv   (camera_id x hour panel joined with Weather, AQ, POIs)
  - data/processed/camera_master.csv        (100-camera metadata, health, POI proximity, zone)
  - data/processed/cctv_sample_images.csv   (low / medium / peak traffic sample images per camera)
  - data/processed/cleansing_report.json    (data quality & pipeline audit metrics)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
INTERIM_DIR = ROOT_DIR / "data" / "interim"
RAW_EXT_DIR = ROOT_DIR / "data" / "raw" / "external"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Siam Square (Bangkok CBD reference point)
CBD_LAT, CBD_LON = 13.7466, 100.5347


def haversine_matrix(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Vectorized Haversine distance in kilometers between two coordinate arrays."""
    r = 6371.0
    lat1_r = np.radians(lat1)[:, None]
    lon1_r = np.radians(lon1)[:, None]
    lat2_r = np.radians(lat2)[None, :]
    lon2_r = np.radians(lon2)[None, :]
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def assign_urban_zone(lat: float, lon: float) -> str:
    """Classify Bangkok CCTV camera into intuitive urban mobility zones."""
    if lon < 100.498:
        return "Thonburi (West Bank)"
    if lat >= 13.795:
        return "North Corridor (Chatuchak–Lat Phrao)"
    if lon >= 100.562:
        return "East / Ratchada–Sukhumvit"
    if 13.720 <= lat <= 13.760 and 100.515 <= lon <= 100.562:
        return "Inner CBD (Siam–Silom–Asok)"
    if lat < 13.720:
        return "South / Rama III–Yan Nawa"
    return "Old Town & Civic Center (Phra Nakhon–Dusit)"


def assign_time_period(hour: int) -> str:
    if 0 <= hour <= 5:
        return "Late Night (00-05)"
    if 6 <= hour <= 9:
        return "Morning Rush (06-09)"
    if 10 <= hour <= 15:
        return "Midday (10-15)"
    if 16 <= hour <= 19:
        return "Evening Rush (16-19)"
    return "Night (20-23)"


def robust_scale_0_100(s: pd.Series) -> pd.Series:
    """Scale a camera's metric to 0-100 using 2nd and 98th percentiles to resist outliers."""
    lo = s.quantile(0.02)
    hi = s.quantile(0.98)
    if pd.isna(lo) or pd.isna(hi) or hi - lo < 1e-6:
        return pd.Series(50.0, index=s.index)
    return ((s - lo) / (hi - lo)).clip(0.0, 1.0) * 100.0


def main() -> None:
    print("=== Stage 3: Data Cleansing, Normalization & Integration ===")

    # 1. Load inputs
    raw_feat = pd.read_csv(INTERIM_DIR / "cctv_raw_features.csv", parse_dates=["timestamp"])
    raw_feat.rename(
        columns={
            "fg_ratio": "fg_occupancy",
            "delta_edge_energy": "edge_density",
            "frame_diff_prev": "motion_delta",
        },
        inplace=True,
    )
    cctv_info = pd.read_csv(ROOT_DIR / "cctv_info.csv")
    weather = pd.read_csv(RAW_EXT_DIR / "bangkok_weather_hourly.csv", parse_dates=["timestamp_hour"])
    aq = pd.read_csv(RAW_EXT_DIR / "bangkok_air_quality_hourly.csv", parse_dates=["timestamp_hour"])
    pois = pd.read_csv(RAW_EXT_DIR / "bangkok_osm_pois.csv")
    districts = pd.read_csv(RAW_EXT_DIR / "bangkok_districts_scraped.csv")

    total_raw = len(raw_feat)

    # 2. Camera health audit before filtering
    health = (
        raw_feat.groupby("camera_id", as_index=False)
        .agg(
            total_frames=("filename", "count"),
            corrupted_frames=("is_corrupted", "sum"),
            blackout_frames=("is_blackout", "sum"),
            frozen_frames=("is_frozen", "sum"),
            avg_brightness=("brightness_mean", "mean"),
            avg_glare=("glare_ratio", "mean"),
        )
    )
    health["valid_frames"] = (
        health["total_frames"]
        - health["corrupted_frames"]
        - health["blackout_frames"]
        - health["frozen_frames"]
    ).clip(lower=0)
    health["valid_rate_pct"] = (health["valid_frames"] / health["total_frames"] * 100.0).round(2)

    # 3. Filter invalid & duplicate frames
    valid_mask = (
        (raw_feat["is_corrupted"] == 0)
        & (raw_feat["is_blackout"] == 0)
        & (raw_feat["is_frozen"] == 0)
        & raw_feat["timestamp"].notna()
        & raw_feat["fg_occupancy"].notna()
    )
    df = raw_feat.loc[valid_mask].copy()
    before_dedup = len(df)
    df.drop_duplicates(subset=["camera_id", "timestamp"], keep="first", inplace=True)
    duplicates_removed = before_dedup - len(df)

    # 4. Per-camera normalization -> Traffic Congestion Index (0-100)
    # Combines foreground occupancy (50%), foreground intensity (25%), and edge density (25%)
    df["occ_norm"] = df.groupby("camera_id")["fg_occupancy"].transform(robust_scale_0_100)
    df["int_norm"] = df.groupby("camera_id")["fg_intensity"].transform(robust_scale_0_100)
    df["edge_norm"] = df.groupby("camera_id")["edge_density"].transform(robust_scale_0_100)

    df["traffic_index"] = (
        0.50 * df["occ_norm"] + 0.25 * df["int_norm"] + 0.25 * df["edge_norm"]
    ).round(2)

    cam_mean = df.groupby("camera_id")["traffic_index"].transform("mean")
    cam_std = df.groupby("camera_id")["traffic_index"].transform("std").replace(0, np.nan)
    df["traffic_zscore"] = ((df["traffic_index"] - cam_mean) / cam_std).fillna(0.0).round(3)

    # Save 3 representative sample images per camera (Low, Median, Peak traffic) for Dashboard visual inspection
    sample_rows = []
    for cam_id, grp in df.groupby("camera_id"):
        grp_day = grp[(grp["timestamp"].dt.hour >= 7) & (grp["timestamp"].dt.hour <= 18)]
        g = grp_day if len(grp_day) >= 10 else grp
        g_sorted = g.sort_values("traffic_index")
        picks = [
            ("Low Traffic", g_sorted.iloc[max(0, int(len(g_sorted) * 0.05))]),
            ("Moderate Traffic", g_sorted.iloc[len(g_sorted) // 2]),
            ("Peak Traffic", g_sorted.iloc[min(len(g_sorted) - 1, int(len(g_sorted) * 0.96))]),
        ]
        for label, row in picks:
            sample_rows.append({
                "camera_id": int(cam_id),
                "sample_type": label,
                "timestamp": row["timestamp"],
                "traffic_index": float(row["traffic_index"]),
                "fg_occupancy": float(row["fg_occupancy"]),
                "edge_density": float(row["edge_density"]),
                "rel_path": row["rel_path"],
            })
    sample_df = pd.DataFrame(sample_rows)
    sample_df.to_csv(PROCESSED_DIR / "cctv_sample_images.csv", index=False)

    # 5. Spatial Enrichment: Camera POI proximity & Bangkok zones
    cam = cctv_info.merge(health, on="camera_id", how="left")
    cam["location_clean"] = cam["location_en"].fillna(cam["location"]).replace("connect BMAcctv", np.nan).fillna(cam["location"])
    cam["urban_zone"] = [assign_urban_zone(lat, lon) for lat, lon in zip(cam["latitude"], cam["longitude"])]
    cam["dist_to_cbd_km"] = haversine_matrix(
        cam["latitude"].to_numpy(),
        cam["longitude"].to_numpy(),
        np.array([CBD_LAT]),
        np.array([CBD_LON]),
    )[:, 0].round(2)

    cam_lats = cam["latitude"].to_numpy()
    cam_lons = cam["longitude"].to_numpy()

    for ptype, prefix in [
        ("transit_station", "transit"),
        ("education", "education"),
        ("shopping_mall", "mall"),
        ("hospital", "hospital"),
    ]:
        sub = pois[pois["poi_type"] == ptype]
        if len(sub) > 0:
            dmat = haversine_matrix(cam_lats, cam_lons, sub["latitude"].to_numpy(), sub["longitude"].to_numpy())
            cam[f"dist_nearest_{prefix}_km"] = dmat.min(axis=1).round(3)
            cam[f"{prefix}_count_1km"] = (dmat <= 1.0).sum(axis=1).astype(int)
        else:
            cam[f"dist_nearest_{prefix}_km"] = np.nan
            cam[f"{prefix}_count_1km"] = 0

    cam["total_poi_1km"] = (
        cam["transit_count_1km"]
        + cam["education_count_1km"]
        + cam["mall_count_1km"]
        + cam["hospital_count_1km"]
    )

    # Geospatially assign each camera to its nearest scraped Bangkok District (Khet)
    if len(districts) > 0 and {"latitude", "longitude"}.issubset(districts.columns):
        d_dist = haversine_matrix(
            cam_lats, cam_lons,
            districts["latitude"].to_numpy(), districts["longitude"].to_numpy(),
        )
        nearest_idx = d_dist.argmin(axis=1)
        cam["district_en"] = districts["district_en"].iloc[nearest_idx].to_numpy()
        cam["district_th"] = districts["district_th"].iloc[nearest_idx].to_numpy()
        cam["district_population"] = districts["population"].iloc[nearest_idx].to_numpy()
    else:
        cam["district_en"] = "Unknown"
        cam["district_th"] = ""
        cam["district_population"] = np.nan

    # 6. Aggregate valid frames to Hourly Camera Panel
    df["timestamp_hour"] = df["timestamp"].dt.floor("h")
    hourly = (
        df.groupby(["camera_id", "timestamp_hour"], as_index=False)
        .agg(
            frame_count=("filename", "count"),
            traffic_index=("traffic_index", "mean"),
            traffic_index_max=("traffic_index", "max"),
            traffic_zscore=("traffic_zscore", "mean"),
            fg_occupancy=("fg_occupancy", "mean"),
            fg_intensity=("fg_intensity", "mean"),
            edge_density=("edge_density", "mean"),
            motion_delta=("motion_delta", "mean"),
            brightness_mean=("brightness_mean", "mean"),
            saturation_mean=("saturation_mean", "mean"),
            glare_ratio=("glare_ratio", "mean"),
        )
    )

    # Temporal features
    hourly["date"] = hourly["timestamp_hour"].dt.strftime("%Y-%m-%d")
    hourly["hour"] = hourly["timestamp_hour"].dt.hour
    hourly["day_of_week"] = hourly["timestamp_hour"].dt.dayofweek
    hourly["day_name"] = hourly["timestamp_hour"].dt.day_name()
    hourly["is_weekend"] = (hourly["day_of_week"] >= 5).astype(int)
    hourly["time_period"] = hourly["hour"].apply(assign_time_period)
    hourly["hour_sin"] = np.sin(2 * np.pi * hourly["hour"] / 24.0).round(4)
    hourly["hour_cos"] = np.cos(2 * np.pi * hourly["hour"] / 24.0).round(4)

    # Join external Weather & Air Quality on timestamp_hour
    hourly = hourly.merge(weather, on="timestamp_hour", how="left")
    hourly = hourly.merge(aq, on="timestamp_hour", how="left")

    # Join static camera spatial features
    cam_cols_for_join = [
        "camera_id", "location_clean", "latitude", "longitude", "urban_zone",
        "dist_to_cbd_km", "dist_nearest_transit_km", "transit_count_1km",
        "education_count_1km", "mall_count_1km", "hospital_count_1km", "total_poi_1km",
    ]
    hourly = hourly.merge(cam[cam_cols_for_join], on="camera_id", how="left")

    # Round float columns cleanly
    for col in ["traffic_index", "traffic_index_max", "traffic_zscore", "fg_occupancy",
                "fg_intensity", "edge_density", "motion_delta", "brightness_mean",
                "saturation_mean", "glare_ratio"]:
        hourly[col] = hourly[col].round(4)

    # Compute per-camera summary KPIs and attach to camera_master
    cam_kpi = (
        hourly.groupby("camera_id", as_index=False)
        .agg(
            mean_traffic=("traffic_index", "mean"),
            std_traffic=("traffic_index", "std"),
            max_traffic=("traffic_index", "max"),
            hours_observed=("timestamp_hour", "nunique"),
        )
    )
    weekday_avg = hourly[hourly["is_weekend"] == 0].groupby("camera_id")["traffic_index"].mean().rename("weekday_mean_traffic")
    weekend_avg = hourly[hourly["is_weekend"] == 1].groupby("camera_id")["traffic_index"].mean().rename("weekend_mean_traffic")
    morning_avg = hourly[hourly["hour"].isin([7, 8, 9])].groupby("camera_id")["traffic_index"].mean().rename("morning_rush_traffic")
    evening_avg = hourly[hourly["hour"].isin([16, 17, 18, 19])].groupby("camera_id")["traffic_index"].mean().rename("evening_rush_traffic")
    peak_hour = (
        hourly.groupby(["camera_id", "hour"])["traffic_index"].mean()
        .reset_index()
        .sort_values(["camera_id", "traffic_index"], ascending=[True, False])
        .drop_duplicates("camera_id")
        .set_index("camera_id")["hour"]
        .rename("peak_hour")
    )

    cam = (
        cam.merge(cam_kpi, on="camera_id", how="left")
        .merge(weekday_avg, on="camera_id", how="left")
        .merge(weekend_avg, on="camera_id", how="left")
        .merge(morning_avg, on="camera_id", how="left")
        .merge(evening_avg, on="camera_id", how="left")
        .merge(peak_hour, on="camera_id", how="left")
    )
    cam["weekday_weekend_diff"] = (cam["weekday_mean_traffic"] - cam["weekend_mean_traffic"]).round(2)
    cam["morning_evening_ratio"] = (cam["morning_rush_traffic"] / cam["evening_rush_traffic"].replace(0, np.nan)).round(3)

    # Save processed datasets
    hourly.to_csv(PROCESSED_DIR / "cctv_hourly_master.csv", index=False)
    cam.to_csv(PROCESSED_DIR / "camera_master.csv", index=False)

    report = {
        "raw_images_total": int(total_raw),
        "corrupted_removed": int(raw_feat["is_corrupted"].sum()),
        "blackout_removed": int(raw_feat["is_blackout"].sum()),
        "frozen_removed": int(raw_feat["is_frozen"].sum()),
        "duplicates_removed": int(duplicates_removed),
        "valid_images_retained": int(len(df)),
        "retention_rate_pct": round(len(df) / total_raw * 100.0, 2),
        "hourly_panel_rows": int(len(hourly)),
        "cameras_count": int(cam["camera_id"].nunique()),
        "date_range": [str(hourly["timestamp_hour"].min()), str(hourly["timestamp_hour"].max())],
        "rainy_hours_count": int(weather["is_raining"].sum()),
        "total_osm_pois": int(len(pois)),
        "bangkok_districts_scraped": int(len(districts)),
    }
    (PROCESSED_DIR / "cleansing_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=== Stage 3 Complete ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
