"""
Stage 4: Data Science - Spatio-Temporal Clustering, Statistical Analysis,
Predictive Modeling, and Anomaly Detection.

Outputs (saved to data/processed/):
  - camera_clusters.csv       (100 cameras with K-Means cluster labels & 2D PCA coordinates)
  - cluster_profiles.csv      (24h weekday/weekend curves per cluster)
  - statistical_insights.json (Rain impact tests, AQ correlations, weekday/weekend stats, POI insights)
  - model_metrics.json        (Temporal split evaluation: Ridge vs RandomForest vs HistGradientBoosting)
  - feature_importance.csv    (Permutation importance of best model)
  - model_predictions.csv     (Held-out test set Actual vs Predicted traffic_index)
  - traffic_anomalies.csv     (Detected unusual congestion spikes across Bangkok)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"


def run_camera_clustering(hourly: pd.DataFrame, cam: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Cluster 100 cameras by their 48-dim (24h weekday + 24h weekend) traffic profiles."""
    print("[DS 1/4] Running Spatio-Temporal Camera Clustering (K-Means + PCA)...")
    piv = (
        hourly.groupby(["camera_id", "is_weekend", "hour"])["traffic_index"]
        .mean()
        .unstack(["is_weekend", "hour"])
    )
    piv = piv.interpolate(axis=1, limit_direction="both").fillna(piv.mean().mean())
    piv.columns = [f"{'wknd' if w == 1 else 'wkdy'}_h{h:02d}" for w, h in piv.columns]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(piv.to_numpy())

    kmeans = KMeans(n_clusters=4, random_state=42, n_init=20)
    labels = kmeans.fit_predict(X_scaled)
    sil = float(silhouette_score(X_scaled, labels))

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)

    cluster_df = pd.DataFrame({
        "camera_id": piv.index,
        "cluster_id": labels,
        "pca_1": coords[:, 0].round(4),
        "pca_2": coords[:, 1].round(4),
    })

    # Automatically name clusters by inspecting their rush-hour / weekend signatures
    merged_tmp = hourly.merge(cluster_df[["camera_id", "cluster_id"]], on="camera_id", how="left")
    prof = (
        merged_tmp.groupby(["cluster_id", "is_weekend", "hour"], as_index=False)["traffic_index"]
        .mean()
    )

    sig = []
    for cid in range(4):
        sub = merged_tmp[merged_tmp["cluster_id"] == cid]
        morn = sub[(sub["is_weekend"] == 0) & (sub["hour"].isin([7, 8, 9]))]["traffic_index"].mean()
        eve = sub[(sub["is_weekend"] == 0) & (sub["hour"].isin([16, 17, 18, 19]))]["traffic_index"].mean()
        night = sub[sub["hour"].isin([21, 22, 23, 0, 1])]["traffic_index"].mean()
        wknd = sub[sub["is_weekend"] == 1]["traffic_index"].mean()
        wkdy = sub[sub["is_weekend"] == 0]["traffic_index"].mean()
        sig.append({
            "cluster_id": cid,
            "morn": morn,
            "eve": eve,
            "night": night,
            "wkdy_diff": wkdy - wknd,
            "overall": sub["traffic_index"].mean(),
        })
    sig_df = pd.DataFrame(sig)

    # Assign descriptive, non-overlapping archetype names
    remaining = set(range(4))
    name_map: dict[int, str] = {}

    # 1. Highest overall / sustained CBD congestion
    c_cbd = int(sig_df.loc[sig_df["overall"].idxmax(), "cluster_id"])
    name_map[c_cbd] = "High-Density CBD Core"
    remaining.remove(c_cbd)

    # 2. Highest morning-to-evening bias (commuter / school inbound)
    sub_rem = sig_df[sig_df["cluster_id"].isin(remaining)].copy()
    sub_rem["morn_bias"] = sub_rem["morn"] - sub_rem["eve"]
    c_morn = int(sub_rem.loc[sub_rem["morn_bias"].idxmax(), "cluster_id"])
    name_map[c_morn] = "Morning Commuter Corridor"
    remaining.remove(c_morn)

    # 3. Highest evening/night activity
    sub_rem = sig_df[sig_df["cluster_id"].isin(remaining)].copy()
    sub_rem["eve_night"] = sub_rem["eve"] + sub_rem["night"]
    c_eve = int(sub_rem.loc[sub_rem["eve_night"].idxmax(), "cluster_id"])
    name_map[c_eve] = "Evening & Commercial Arterial"
    remaining.remove(c_eve)

    # 4. Remaining: Moderate / Balanced Neighborhood Arterial
    for c_last in remaining:
        name_map[c_last] = "Balanced Urban Connector"

    cluster_df["cluster_name"] = cluster_df["cluster_id"].map(name_map)
    prof["cluster_name"] = prof["cluster_id"].map(name_map)

    cam_enriched = cam.merge(cluster_df, on="camera_id", how="left")
    cam_enriched.to_csv(PROCESSED_DIR / "camera_clusters.csv", index=False)
    prof.to_csv(PROCESSED_DIR / "cluster_profiles.csv", index=False)
    print(f"  -> Silhouette score: {sil:.3f} | Cluster counts: {cluster_df['cluster_name'].value_counts().to_dict()}")
    return cam_enriched, prof, sil


def run_statistical_analysis(hourly: pd.DataFrame, cam_enriched: pd.DataFrame) -> dict:
    """Hypothesis tests & correlation analysis across Weather, Air Quality, and POIs."""
    print("[DS 2/4] Running Statistical Impact Analysis (Weather, AQ, POIs)...")

    # 1. Rain vs Dry impact (overall & rush hour)
    dry = hourly[hourly["is_raining"] == 0]["traffic_index"].dropna()
    rain = hourly[hourly["is_raining"] == 1]["traffic_index"].dropna()
    t_stat, p_val = stats.ttest_ind(rain, dry, equal_var=False) if len(rain) > 5 else (0.0, 1.0)
    u_stat, u_pval = stats.mannwhitneyu(rain, dry, alternative="two-sided") if len(rain) > 5 else (0.0, 1.0)

    rush = hourly[hourly["hour"].isin([7, 8, 9, 16, 17, 18, 19])]
    dry_rush = rush[rush["is_raining"] == 0]["traffic_index"].dropna()
    rain_rush = rush[rush["is_raining"] == 1]["traffic_index"].dropna()

    # Glare ratio during rain vs dry (connects directly to Slide 5: wet-road reflections!)
    glare_dry = float(hourly[hourly["is_raining"] == 0]["glare_ratio"].mean())
    glare_rain = float(hourly[hourly["is_raining"] == 1]["glare_ratio"].mean()) if len(rain) > 0 else glare_dry

    # 2. Weekday vs Weekend
    wkdy = hourly[hourly["is_weekend"] == 0]["traffic_index"].dropna()
    wknd = hourly[hourly["is_weekend"] == 1]["traffic_index"].dropna()
    w_t, w_p = stats.ttest_ind(wkdy, wknd, equal_var=False)

    # 3. Citywide hourly Traffic vs Air Quality (same-hour & lagged)
    city_hr = (
        hourly.groupby("timestamp_hour", as_index=False)
        .agg(
            traffic_index=("traffic_index", "mean"),
            pm2_5=("pm2_5", "mean"),
            pm10=("pm10", "mean"),
            nitrogen_dioxide=("nitrogen_dioxide", "mean"),
            carbon_monoxide=("carbon_monoxide", "mean"),
            us_aqi=("us_aqi", "mean"),
            rain=("rain", "mean"),
            temperature_2m=("temperature_2m", "mean"),
        )
        .sort_values("timestamp_hour")
    )
    aq_corrs = {}
    for col in ["pm2_5", "nitrogen_dioxide", "carbon_monoxide", "us_aqi"]:
        valid = city_hr[["traffic_index", col]].dropna()
        r_val, r_p = stats.pearsonr(valid["traffic_index"], valid[col]) if len(valid) > 10 else (0.0, 1.0)
        # Lag-1h (traffic at t vs AQ at t+1h)
        lag_df = pd.DataFrame({
            "traffic": city_hr["traffic_index"],
            "aq_lead1": city_hr[col].shift(-1),
        }).dropna()
        r_lag1 = float(stats.pearsonr(lag_df["traffic"], lag_df["aq_lead1"])[0]) if len(lag_df) > 10 else 0.0
        aq_corrs[col] = {
            "pearson_r": round(float(r_val), 4),
            "p_value": round(float(r_p), 6),
            "lag1h_r": round(r_lag1, 4),
        }

    # 4. Spatial POI Correlations across the 100 cameras
    poi_corrs = {}
    for col in ["dist_to_cbd_km", "dist_nearest_transit_km", "transit_count_1km", "education_count_1km", "mall_count_1km", "total_poi_1km"]:
        valid = cam_enriched[["mean_traffic", col]].dropna()
        if len(valid) > 10 and valid[col].std() > 0:
            r_val, r_p = stats.pearsonr(valid["mean_traffic"], valid[col])
            poi_corrs[col] = {"pearson_r": round(float(r_val), 4), "p_value": round(float(r_p), 5)}

    # 5. Peak hours summary
    hourly_curve = hourly.groupby("hour")["traffic_index"].mean()
    peak_hr = int(hourly_curve.idxmax())
    quiet_hr = int(hourly_curve.idxmin())

    insights = {
        "overall": {
            "mean_traffic_index": round(float(hourly["traffic_index"].mean()), 2),
            "peak_hour": peak_hr,
            "peak_hour_traffic": round(float(hourly_curve.loc[peak_hr]), 2),
            "quietest_hour": quiet_hr,
            "quietest_hour_traffic": round(float(hourly_curve.loc[quiet_hr]), 2),
        },
        "rain_impact": {
            "dry_mean": round(float(dry.mean()), 2),
            "rain_mean": round(float(rain.mean()), 2) if len(rain) else None,
            "diff_points": round(float(rain.mean() - dry.mean()), 2) if len(rain) else 0.0,
            "rush_dry_mean": round(float(dry_rush.mean()), 2),
            "rush_rain_mean": round(float(rain_rush.mean()), 2) if len(rain_rush) else None,
            "welch_t_stat": round(float(t_stat), 3),
            "welch_p_value": round(float(p_val), 6),
            "mannwhitney_p_value": round(float(u_pval), 6),
            "glare_dry_mean": round(glare_dry, 5),
            "glare_rain_mean": round(glare_rain, 5),
            "rainy_observations": int(len(rain)),
        },
        "weekday_vs_weekend": {
            "weekday_mean": round(float(wkdy.mean()), 2),
            "weekend_mean": round(float(wknd.mean()), 2),
            "diff_points": round(float(wkdy.mean() - wknd.mean()), 2),
            "welch_p_value": round(float(w_p), 6),
        },
        "air_quality_correlations": aq_corrs,
        "spatial_poi_correlations": poi_corrs,
    }
    (PROCESSED_DIR / "statistical_insights.json").write_text(json.dumps(insights, indent=2), encoding="utf-8")
    return insights


def run_predictive_modeling(hourly: pd.DataFrame) -> dict:
    """Train & evaluate 3 regression models predicting hourly camera traffic_index (strict temporal split)."""
    print("[DS 3/4] Training Predictive Models (Temporal Split: Aug 25-29 train, Aug 30-31 test)...")
    df = hourly.sort_values(["camera_id", "timestamp_hour"]).copy()

    # Lagged traffic features per camera
    df["traffic_lag_1h"] = df.groupby("camera_id")["traffic_index"].shift(1)
    df["traffic_lag_2h"] = df.groupby("camera_id")["traffic_index"].shift(2)
    df["traffic_lag_24h"] = df.groupby("camera_id")["traffic_index"].shift(24)

    # Strict temporal split (Days 1-5 train, Days 6-7 test)
    split_ts = pd.Timestamp("2026-08-30 00:00:00")
    train_raw = df[df["timestamp_hour"] < split_ts].copy()
    test_raw = df[df["timestamp_hour"] >= split_ts].copy()

    # Camera-hour historical baseline computed ONLY on training set (zero leakage!)
    cam_hr_base = (
        train_raw.groupby(["camera_id", "hour"])["traffic_index"]
        .mean()
        .rename("cam_hour_baseline")
        .reset_index()
    )
    train_df = train_raw.merge(cam_hr_base, on=["camera_id", "hour"], how="left")
    test_df = test_raw.merge(cam_hr_base, on=["camera_id", "hour"], how="left")

    feature_cols = [
        "cam_hour_baseline",
        "traffic_lag_1h",
        "traffic_lag_2h",
        "traffic_lag_24h",
        "hour_sin",
        "hour_cos",
        "day_of_week",
        "is_weekend",
        "temperature_2m",
        "relative_humidity_2m",
        "rain",
        "cloud_cover",
        "wind_speed_10m",
        "pm2_5",
        "nitrogen_dioxide",
        "dist_to_cbd_km",
        "dist_nearest_transit_km",
        "total_poi_1km",
    ]
    feature_cols = [c for c in feature_cols if c in train_df.columns]

    train_clean = train_df.dropna(subset=feature_cols + ["traffic_index"]).copy()
    test_clean = test_df.dropna(subset=feature_cols + ["traffic_index"]).copy()

    X_train, y_train = train_clean[feature_cols], train_clean["traffic_index"]
    X_test, y_test = test_clean[feature_cols], test_clean["traffic_index"]

    models = {
        "Ridge Regression (Linear Baseline)": Ridge(alpha=10.0),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=120, max_depth=12, min_samples_leaf=5, n_jobs=-1, random_state=42
        ),
        "HistGradientBoosting Regressor": HistGradientBoostingRegressor(
            max_iter=250, max_depth=8, learning_rate=0.06, min_samples_leaf=20, random_state=42
        ),
    }

    results = {}
    best_name = ""
    best_r2 = -999.0
    best_model = None
    best_preds = None

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = np.clip(model.predict(X_test), 0.0, 100.0)
        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        r2 = float(r2_score(y_test, preds))
        results[name] = {
            "mae": round(mae, 3),
            "rmse": round(rmse, 3),
            "r2": round(r2, 4),
        }
        print(f"  -> {name}: MAE={mae:.2f}, RMSE={rmse:.2f}, R2={r2:.4f}")
        if r2 > best_r2:
            best_r2 = r2
            best_name = name
            best_model = model
            best_preds = preds

    # Permutation importance on best model
    perm = permutation_importance(best_model, X_test, y_test, n_repeats=5, random_state=42, n_jobs=-1)
    imp_df = (
        pd.DataFrame({
            "feature": feature_cols,
            "importance_mean": perm.importances_mean.round(5),
            "importance_std": perm.importances_std.round(5),
        })
        .sort_values("importance_mean", ascending=False)
    )
    imp_df.to_csv(PROCESSED_DIR / "feature_importance.csv", index=False)

    # Save test predictions for Dashboard
    pred_out = test_clean[["camera_id", "location_clean", "urban_zone", "timestamp_hour", "hour", "rain", "traffic_index"]].copy()
    pred_out["predicted_traffic"] = np.round(best_preds, 2)
    pred_out["error"] = (pred_out["traffic_index"] - pred_out["predicted_traffic"]).round(2)
    pred_out.to_csv(PROCESSED_DIR / "model_predictions.csv", index=False)

    metrics_payload = {
        "split_date": "2026-08-30",
        "train_rows": int(len(train_clean)),
        "test_rows": int(len(test_clean)),
        "best_model": best_name,
        "models": results,
    }
    (PROCESSED_DIR / "model_metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    return metrics_payload


def run_anomaly_detection(hourly: pd.DataFrame) -> pd.DataFrame:
    """Detect unusual traffic congestion spikes (> 2.2 sigma above camera-hour baseline)."""
    print("[DS 4/4] Running Spatio-Temporal Traffic Anomaly Detection...")
    base = (
        hourly.groupby(["camera_id", "hour"])["traffic_index"]
        .agg(expected_traffic="mean", expected_std="std")
        .reset_index()
    )
    df = hourly.merge(base, on=["camera_id", "hour"], how="left")
    df["expected_std"] = df["expected_std"].fillna(5.0).clip(lower=4.0)
    df["residual"] = df["traffic_index"] - df["expected_traffic"]
    df["anomaly_z"] = df["residual"] / df["expected_std"]

    anomalies = (
        df[(df["anomaly_z"] >= 2.0) & (df["traffic_index"] >= 70.0)]
        .sort_values("anomaly_z", ascending=False)
        [["camera_id", "location_clean", "urban_zone", "latitude", "longitude",
          "timestamp_hour", "day_name", "hour", "traffic_index", "expected_traffic",
          "anomaly_z", "rain", "rain_category", "pm2_5"]]
        .head(200)
        .copy()
    )
    for c in ["traffic_index", "expected_traffic", "anomaly_z"]:
        anomalies[c] = anomalies[c].round(2)

    anomalies.to_csv(PROCESSED_DIR / "traffic_anomalies.csv", index=False)
    print(f"  -> Flagged {len(anomalies)} top anomalous congestion spikes")
    return anomalies


def main() -> None:
    print("=== Stage 4: Data Science Analysis & Predictive Modeling ===")
    hourly = pd.read_csv(PROCESSED_DIR / "cctv_hourly_master.csv", parse_dates=["timestamp_hour"])
    cam = pd.read_csv(PROCESSED_DIR / "camera_master.csv")

    cam_enriched, _, sil = run_camera_clustering(hourly, cam)
    insights = run_statistical_analysis(hourly, cam_enriched)
    metrics = run_predictive_modeling(hourly)
    anomalies = run_anomaly_detection(hourly)

    print("=== Stage 4 Complete ===")
    print(f"Best Model: {metrics['best_model']} -> {metrics['models'][metrics['best_model']]}")
    print(f"Cluster Silhouette: {sil:.3f} | Top Anomalies: {len(anomalies)}")
    print(f"Rain Impact: Dry={insights['rain_impact']['dry_mean']} vs Rain={insights['rain_impact']['rain_mean']} (p={insights['rain_impact']['welch_p_value']})")


if __name__ == "__main__":
    main()
