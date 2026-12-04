# Bangkok CCTV Traffic & Environmental Pulse
**2110403 Data Science and Data Engineering (DSDE-CEDT) — Project (2026/1)**

An end-to-end Data Engineering, Computer Vision, Data Science, and Business Intelligence pipeline that transforms **61,319 raw Bangkok Metropolitan Administration (BMA) CCTV images** across **100 camera locations** (Aug 25–31, 2026) into structured traffic intelligence, enriched with **4 external scraped/API datasets** and presented via an interactive **Streamlit + Plotly BI Dashboard**.

---

## End-to-End Architecture Diagram

```mermaid
flowchart LR
    subgraph S0["Raw Inputs & External Scraping (4 Sources)"]
        A1["61,319 Raw BMA CCTV Images\n(100 Cameras, 7 Days)"]
        A2["cctv_info.csv\n(Lat/Lon, Location Metadata)"]
        E1["Source 1: Open-Meteo\nHistorical Weather API"]
        E2["Source 2: Open-Meteo\nAir Quality API (PM2.5, NO2, CO)"]
        E3["Source 3: Wikidata SPARQL\n367 Bangkok POIs"]
        E4["Source 4: Wikipedia HTML Scrape\n50 Bangkok Districts"]
    end

    subgraph S1["Component 1: Data Engineering"]
        B1["Parallel CV Feature Extraction\n(8-Core Adaptive Day/Night\nMedian Background Subtraction)"]
        B2["Automated Quality Screening\n(504 Corrupted, 6 Blackout,\n585 Frozen Frames Removed)"]
        B3["Camera-Level Normalization (0-100)\n+ Spatial/Temporal Integration\n(10,579 Camera-Hour Panel)"]
    end

    subgraph S2["Component 2: Data Science"]
        C1["K-Means + PCA Clustering\n(4 Camera Archetypes)"]
        C2["Statistical Hypothesis Tests\n(Rain Impact, AQ Lag Corr)"]
        C3["Predictive Modeling\n(Ridge vs RF vs HGB,\nTemporal Split R²=0.477)"]
        C4["Anomaly Detection\n(51 Congestion Spikes)"]
    end

    subgraph S3["Component 3 & 4: BI & Insights"]
        D1["Streamlit + Plotly\n5-Tab Interactive Dashboard"]
        D2["Actionable Urban Mobility\n& Environmental Insights"]
    end

    A1 --> B1 --> B2 --> B3
    A2 --> B3
    E1 --> B3
    E2 --> B3
    E3 --> B3
    E4 --> B3
    B3 --> C1 --> D1
    B3 --> C2 --> D1
    B3 --> C3 --> D1
    B3 --> C4 --> D1
    D1 --> D2
```

---

## Project Structure

```text
├── run_pipeline.py                  # One-command end-to-end orchestrator
├── app.py                           # Interactive 5-tab Streamlit + Plotly BI Dashboard
├── requirements.txt                 # Python dependencies
├── PRESENTATION_GUIDE.md            # 15-min YouTube video script, slide outline & Discord template
├── cctv_info.csv                    # Provided 100-camera metadata
├── cctv_images/                     # Provided 61,319 raw CCTV images (100 camera folders)
├── src/
│   ├── scrape_external_data.py      # Stage 1: 4 external data sources (APIs + HTML scraping)
│   ├── extract_image_features.py    # Stage 2: Parallel CV feature extraction & quality checks
│   ├── clean_and_integrate.py       # Stage 3: Cleansing, normalization & spatial/temporal joins
│   └── analyze_and_model.py         # Stage 4: Clustering, stats, ML forecasting & anomalies
└── data/
    ├── raw/external/                # Scraped Weather, AQ, POIs, Districts CSVs
    ├── interim/                     # Raw extracted CV features (61,319 rows)
    └── processed/                   # Final analytical tables, model outputs & JSON reports
```

---

## Required Task: Additional Data Collection (4 External Sources)

| # | Source | Method | Records Collected | Purpose in Analysis |
|---|---|---|---|---|
| 1 | **Open-Meteo Historical Weather API** | REST API (`archive-api.open-meteo.com`) | 168 hourly rows (Aug 25–31, 2026) | Quantify rain-induced congestion & wet-road glare |
| 2 | **Open-Meteo Air Quality API** | REST API (`air-quality-api.open-meteo.com`) | 168 hourly rows (PM2.5, PM10, NO₂, CO, AQI) | Measure traffic-to-pollution correlation & 1h lag |
| 3 | **Wikidata Geospatial SPARQL API** | SPARQL Query (`query.wikidata.org`) | 367 POIs (143 Transit, 125 Edu, 57 Hospitals, 42 Malls) | Spatial proximity & urban POI density around each camera |
| 4 | **Wikipedia Bangkok Districts** | HTML Table Scraping (`List_of_districts_of_Bangkok`) | 50 Bangkok Districts (population, coordinates) | Spatial district mapping & demographic context |

---

## Key Analytical Insights (Component 4)

1. **Data Quality & CCTV Reliability (Data Engineering):** Out of **61,319 raw images**, automated screening identified and removed **504 corrupted JPEGs**, **6 blackout feeds**, and **585 frozen frames**, yielding **60,224 valid observations (98.21% retention)** aggregated into a **10,579 camera-hour** master panel.
2. **Rain Significantly Amplifies Congestion & Glare:** Across 5,157 rainy camera-hour observations, rainfall increased Bangkok's Traffic Congestion Index from **32.50 (Dry)** to **36.85 (Rain)** (**+4.35 pts / +13.4%**, Welch *t* = 11.49, *p* < 0.0001). During rush hours, traffic rose from **39.61 → 44.31 (+4.70 pts)**, while nighttime/wet-road glare rose **+8.2%**.
3. **Traffic Strongly Drives Urban Air Pollution (with a 1-Hour Lag):** Citywide CCTV Traffic Index exhibits strong, statistically significant positive correlations with **Carbon Monoxide (CO: r = +0.537, lag +1h r = +0.561, p < 0.0001)**, **Nitrogen Dioxide (NO₂: r = +0.501, lag +1h r = +0.505, p < 0.0001)**, and **PM2.5 (r = +0.425, p < 0.0001)** — demonstrating that exhaust pollutants accumulate ~1 hour after peak traffic surges.
4. **Clear Temporal Rhythm & 4 Camera Archetypes:** Bangkok traffic peaks sharply at **19:00 (73.22 avg index)** and is lowest at **06:00 (21.40)**, with weekdays averaging **+3.74 pts (+11.7%)** higher than weekends (*p* < 0.0001). K-Means clustering segments the 100 cameras into 4 operational archetypes: *Evening & Commercial Arterial (39)*, *Morning Commuter Corridor (26)*, *Balanced Urban Connector (25)*, and *High-Density CBD Core (10)*.
5. **Non-Linear Forecasting Outperforms Linear Baselines:** Under a strict temporal train/test split (Train: Aug 25–29, Test: Aug 30–31), **Random Forest Regressor** achieved **MAE = 12.14, RMSE = 15.34, R² = 0.477** (vs. linear Ridge Baseline R² = 0.015), while anomaly detection flagged **51 unusual congestion spikes** (`Z ≥ 2.0`).

---

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full end-to-end pipeline (Stages 1 -> 4)
python run_pipeline.py

# (Optional) Re-run Stages 1, 3, 4 reusing already-extracted image features:
python run_pipeline.py --skip-extract

# 3. Launch the Interactive BI Dashboard
streamlit run app.py
```
