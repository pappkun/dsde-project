"""
End-to-End Pipeline Orchestrator for Bangkok CCTV Image Analysis (2110403 DSDE-CEDT)
Runs all 4 data pipeline stages sequentially with timing and failure handling:
  Stage 1: External Data Collection (4 sources: Weather, Air Quality, Wikidata POIs, Wikipedia Districts)
  Stage 2: CCTV Image CV Feature Extraction (61,319 raw images across 100 cameras)
  Stage 3: Data Cleansing, Camera-Level Normalization, Spatial/Temporal Integration
  Stage 4: Data Science Modeling (Clustering, Statistical Tests, Forecasting, Anomaly Detection)

Usage:
  python run_pipeline.py                # Run full end-to-end pipeline
  python run_pipeline.py --skip-extract # Re-run stages 1, 3, 4 (reuses extracted image features)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent


def run_stage(label: str, script_rel: str) -> None:
    print(f"\n{'=' * 70}\nRunning {label} ({script_rel})\n{'=' * 70}")
    t0 = time.time()
    result = subprocess.run([sys.executable, str(ROOT_DIR / script_rel)], cwd=str(ROOT_DIR))
    if result.returncode != 0:
        raise SystemExit(f"Stage failed: {label} (exit code {result.returncode})")
    print(f"--> Finished {label} in {time.time() - t0:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bangkok CCTV End-to-End Data Science Pipeline")
    parser.add_argument("--skip-scrape", action="store_true", help="Skip Stage 1 external data scraping")
    parser.add_argument("--skip-extract", action="store_true", help="Skip Stage 2 CCTV image feature extraction")
    args = parser.parse_args()

    t_start = time.time()
    if not args.skip_scrape:
        run_stage("Stage 1: External Data Scraping", "src/scrape_external_data.py")
    if not args.skip_extract:
        run_stage("Stage 2: CCTV Image Feature Extraction", "src/extract_image_features.py")
    run_stage("Stage 3: Cleansing & Integration", "src/clean_and_integrate.py")
    run_stage("Stage 4: Data Science Analysis & Modeling", "src/analyze_and_model.py")

    print(f"\nAll pipeline stages completed successfully in {time.time() - t_start:.1f}s!")
    print("Launch the BI Dashboard with: streamlit run app.py")


if __name__ == "__main__":
    main()
