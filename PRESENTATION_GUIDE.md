# Presentation & Submission Guide (Part 2 — 5%)
**Target Video Length:** 15 minutes (YouTube: Unlisted or Public)  
**Submission Deadline:** Sun 6 Dec 2026 (myCourseVille + Discord `#project-showroom`)

---

## Suggested 15-Minute Slide & Video Breakdown

### Section 1: Problem & Data Overview (3 minutes)
- **Slide 1 — Title & Motivation:** *Bangkok CCTV Traffic & Environmental Pulse* — turning unstructured, messy traffic camera images into actionable urban mobility insights.
- **Slide 2 — Primary Dataset:** 61,319 raw BMA CCTV images across 100 locations (Aug 25–31, 2026) — highlight challenges from real images (varied camera angles, timestamps, night glare, wet-road reflections).
- **Slide 3 — Required Web Scraping (4 External Sources):**
  1. Open-Meteo Historical Weather API (168 hourly rows, 63 rainy hours)
  2. Open-Meteo Air Quality API (168 hourly rows: PM2.5, NO₂, CO, US AQI)
  3. Wikidata SPARQL API (367 Bangkok POIs: Transit, Schools/Unis, Hospitals, Malls)
  4. Wikipedia HTML Scraping (50 Bangkok Districts population & coordinates)

### Section 2: End-to-End Architecture & Component Breakdown (6 minutes)
- **Slide 4 — System Architecture Diagram:** Copy the Mermaid diagram from `README.md` (render via mermaid.live or Canva/Slides) showing Raw Data → Stage 1 Scraping → Stage 2 CV Feature Extraction → Stage 3 Cleansing/Integration → Stage 4 DS/ML → Stage 5 BI Dashboard.
- **Slide 5 — Component 1: Data Engineering:**
  - Road ROI cropping (removes top/bottom timestamp overlays)
  - Automated Data Quality Screening: caught **504 corrupted**, **6 blackout**, and **585 frozen** frames (98.21% valid retention)
  - Per-camera **4-regime (Morning/Midday/Evening/Night) Median Background Subtraction** + camera-level 0–100 normalization (solves diverse camera angles/zooms!)
  - End-to-end orchestrator (`python run_pipeline.py`)
- **Slide 6 — Component 2: Data Science & Modeling:**
  - **Unsupervised Clustering (K-Means + PCA):** 4 distinct Bangkok road archetypes
  - **Statistical Hypothesis Tests:** Rain impact (+4.35 pts, *p* < 0.0001), Weekday vs Weekend (+3.74 pts), Air Quality correlation (CO *r* = +0.561 at +1h lag, NO₂ *r* = +0.505, PM2.5 *r* = +0.425)
  - **Predictive Modeling (Strict Temporal Split Aug 25–29 → Aug 30–31):** Ridge (R²=0.015) vs. HistGradientBoosting (R²=0.453) vs. **Random Forest (R²=0.477, MAE=12.14)**
  - **Anomaly Detection:** 51 unexpected congestion spikes (`Z >= 2.0`)

### Section 3: Live Dashboard Demo & Key Insights (5 minutes)
Run `streamlit run app.py` and screen-record these 5 highlights:
1. **Tab 1 (Spatial Map):** Drag the hour slider from `06:00` → `19:00` to show Bangkok lighting up red during evening rush; toggle coloring by *Cluster Archetype*.
2. **Tab 2 (Temporal, Weather & AQ):** Show the Weekday vs. Weekend curve, Rain Impact bar chart (+13.4% congestion during rain), and Traffic vs. CO/NO₂ dual-axis chart.
3. **Tab 3 (Camera Archetypes & POIs):** Show the 4 K-Means profiles, 2D PCA scatter, and POI density comparison.
4. **Tab 4 (Predictive Model & Anomalies):** Show Actual vs. Predicted forecast curve, Top 20 detected congestion spikes, and Camera Health Monitor.
5. **Tab 5 (CCTV Visual Proof):** Pick 2–3 cameras and show **Low vs. Moderate vs. Peak** raw CCTV images side-by-side — proving the CV Traffic Index matches real traffic!

### Section 4: Actionable Recommendations & Wrap-up (1 minute)
- **Slide 7 — Component 4: Insights & Impact:**
  - Proactive rain-alert traffic signal timing (+13.4% congestion surge during rain)
  - Air quality early warning (~1 hour lead time from CCTV traffic spikes to CO/NO₂ accumulation)
  - Automated BMA CCTV maintenance alerting (identifying frozen/corrupted camera feeds automatically)

---

## Pre-Submission Checklist
- [ ] Export presentation slides as **PDF**
- [ ] Upload **Source Code** (excluding huge `cctv_images/` raw folder if Drive space is limited, or include a link to the dataset + `data/processed/` so the dashboard runs immediately!) + **Slides PDF** to a Google Drive folder
- [ ] Set Google Drive folder sharing to **Anyone with the link → Viewer** (test in an Incognito browser!)
- [ ] Upload 15-min presentation video to **YouTube** as **Unlisted** or **Public** (test in an Incognito browser!)
- [ ] Submit links on **myCourseVille** before **Sun 6 Dec 2026**
- [ ] Post video link + short summary in Discord `#project-showroom`

---

## Ready-to-Post Discord `#project-showroom` Template

> **Bangkok CCTV Traffic & Environmental Pulse (Group XX)**  
> We built an end-to-end Data Engineering & Data Science pipeline transforming **61,319 raw BMA CCTV images** (100 cameras, 7 days) into structured traffic intelligence, enriched with **4 external data sources** (Hourly Weather, Air Quality, 367 Wikidata POIs, and 50 Bangkok Districts). Using per-camera Day/Night median background subtraction, K-Means clustering, Random Forest forecasting (R² = 0.48), and a 5-tab Streamlit BI dashboard, we discovered that rainfall increases Bangkok congestion by **+13.4% (p < 0.0001)** and traffic surges correlate strongly with **CO (r = 0.56)** and **NO₂ (r = 0.50)** accumulation 1 hour later.  
> 🎥 Demo & Presentation Video: `<YOUR_YOUTUBE_LINK>`
