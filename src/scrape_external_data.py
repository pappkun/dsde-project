"""
Stage 1: External Data Collection (Web Scraping & Public APIs)
Collects 4 complementary external data sources for Bangkok (Aug 25 - Aug 31, 2026):
  1. Open-Meteo Historical Weather API (hourly rainfall, temperature, humidity, wind, cloud cover)
  2. Open-Meteo Air Quality API (hourly PM2.5, PM10, NO2, CO, O3, US/EU AQI)
  3. OpenStreetMap Overpass API (geospatial POIs: BTS/MRT stations, schools, malls, hospitals)
  4. Wikipedia Web Scraping (HTML table scraping of Bangkok 50 Districts: population, area, density)
"""

from __future__ import annotations

import json
import re
import time
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pandas as pd
import requests

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_EXT_DIR = ROOT_DIR / "data" / "raw" / "external"
RAW_EXT_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "Bangkok-CCTV-DSDE-Project/1.0 (Academic Research)"}
BKK_LAT, BKK_LON = 13.7563, 100.5018
START_DATE = "2026-08-25"
END_DATE = "2026-08-31"


def fetch_weather() -> pd.DataFrame:
    """Source 1: Open-Meteo Historical Weather API (hourly)."""
    print("[Source 1/4] Fetching Open-Meteo Historical Weather...")
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": BKK_LAT,
        "longitude": BKK_LON,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly": ",".join([
            "temperature_2m",
            "relative_humidity_2m",
            "precipitation",
            "rain",
            "cloud_cover",
            "wind_speed_10m",
            "weather_code",
        ]),
        "timezone": "Asia/Bangkok",
    }
    resp = requests.get(url, params=params, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    payload = resp.json()

    hourly = payload["hourly"]
    df = pd.DataFrame(hourly)
    df.rename(columns={"time": "timestamp_hour"}, inplace=True)
    df["timestamp_hour"] = pd.to_datetime(df["timestamp_hour"])
    df["is_raining"] = (df["rain"].fillna(0) > 0.1).astype(int)
    df["rain_category"] = pd.cut(
        df["rain"].fillna(0),
        bins=[-0.01, 0.1, 2.5, 7.5, 1000],
        labels=["Dry", "Light Rain", "Moderate Rain", "Heavy Rain"],
    ).astype(str)

    out_path = RAW_EXT_DIR / "bangkok_weather_hourly.csv"
    df.to_csv(out_path, index=False)
    print(f"  -> Saved {len(df)} hourly weather records to {out_path.name}")
    return df


def fetch_air_quality() -> pd.DataFrame:
    """Source 2: Open-Meteo Air Quality API (hourly PM2.5, PM10, NO2, CO, AQI)."""
    print("[Source 2/4] Fetching Open-Meteo Air Quality...")
    url = "https://air-quality-api.open-meteo.com/v1/air-quality"
    params = {
        "latitude": BKK_LAT,
        "longitude": BKK_LON,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly": ",".join([
            "pm2_5",
            "pm10",
            "nitrogen_dioxide",
            "carbon_monoxide",
            "ozone",
            "us_aqi",
        ]),
        "timezone": "Asia/Bangkok",
    }
    resp = requests.get(url, params=params, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    payload = resp.json()

    df = pd.DataFrame(payload["hourly"])
    df.rename(columns={"time": "timestamp_hour"}, inplace=True)
    df["timestamp_hour"] = pd.to_datetime(df["timestamp_hour"])

    out_path = RAW_EXT_DIR / "bangkok_air_quality_hourly.csv"
    df.to_csv(out_path, index=False)
    print(f"  -> Saved {len(df)} hourly air quality records to {out_path.name}")
    return df


def fetch_osm_pois() -> pd.DataFrame:
    """Source 3: Wikidata Geospatial SPARQL API for Bangkok POIs (Transit, Schools/Unis, Malls, Hospitals)."""
    print("[Source 3/4] Fetching Bangkok Geospatial POIs via Wikidata SPARQL API...")
    query = """
    SELECT ?item ?itemLabel ?coord ?type WHERE {
      VALUES (?cls ?type) {
        (wd:Q928830 "transit_station")
        (wd:Q55488 "transit_station")
        (wd:Q16917 "hospital")
        (wd:Q11315 "shopping_mall")
        (wd:Q3918 "education")
        (wd:Q3914 "education")
      }
      ?item wdt:P31/wdt:P279? ?cls .
      ?item wdt:P131* wd:Q1861 .
      ?item wdt:P625 ?coord .
      SERVICE wikibase:label { bd:serviceParam wikibase:language "en,th". }
    } LIMIT 2000
    """
    resp = requests.get(
        "https://query.wikidata.org/sparql",
        params={"query": query, "format": "json"},
        headers=HEADERS,
        timeout=45,
    )
    resp.raise_for_status()
    data = resp.json()

    rows = []
    coord_pat = re.compile(r"Point\(([-\d.]+)\s+([-\d.]+)\)")
    for b in data.get("results", {}).get("bindings", []):
        coord_str = b.get("coord", {}).get("value", "")
        m = coord_pat.search(coord_str)
        if not m:
            continue
        lon, lat = float(m.group(1)), float(m.group(2))
        # Filter to Greater Bangkok bounding box
        if not (13.50 <= lat <= 14.05 and 100.30 <= lon <= 100.90):
            continue
        item_uri = b.get("item", {}).get("value", "")
        rows.append({
            "osm_id": item_uri.rsplit("/", 1)[-1],
            "poi_type": b.get("type", {}).get("value", "other"),
            "name": b.get("itemLabel", {}).get("value", "Unknown"),
            "latitude": round(lat, 6),
            "longitude": round(lon, 6),
        })

    df = pd.DataFrame(rows).drop_duplicates(subset=["poi_type", "name"])
    out_path = RAW_EXT_DIR / "bangkok_osm_pois.csv"
    df.to_csv(out_path, index=False)
    print(f"  -> Saved {len(df)} POIs to {out_path.name} ({df['poi_type'].value_counts().to_dict()})")
    return df


class _WikiTableParser(HTMLParser):
    """Lightweight HTML table scraper for Wikipedia tables (zero extra dependencies)."""

    def __init__(self) -> None:
        super().__init__()
        self.tables: list[list[list[str]]] = []
        self._in_table = False
        self._in_row = False
        self._in_cell = False
        self._current_table: list[list[str]] = []
        self._current_row: list[str] = []
        self._current_cell: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attrs_dict = dict(attrs)
        if tag == "table" and "wikitable" in (attrs_dict.get("class") or ""):
            self._in_table = True
            self._current_table = []
        elif self._in_table and tag == "tr":
            self._in_row = True
            self._current_row = []
        elif self._in_row and tag in ("td", "th"):
            self._in_cell = True
            self._current_cell = []

    def handle_endtag(self, tag: str) -> None:
        if self._in_cell and tag in ("td", "th"):
            self._in_cell = False
            text = "".join(self._current_cell).strip()
            text = re.sub(r"\[[^\]]*\]", "", text)
            text = re.sub(r"\s+", " ", text).strip()
            self._current_row.append(text)
        elif self._in_row and tag == "tr":
            self._in_row = False
            if self._current_row:
                self._current_table.append(self._current_row)
        elif self._in_table and tag == "table":
            self._in_table = False
            if self._current_table:
                self.tables.append(self._current_table)

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._current_cell.append(data)


def _clean_number(val: str) -> float | None:
    val = re.sub(r"[^0-9.]", "", val.replace(",", ""))
    try:
        return float(val) if val else None
    except ValueError:
        return None


def scrape_bangkok_districts() -> pd.DataFrame:
    """Source 4: Web Scraping Wikipedia HTML table of Bangkok's 50 districts."""
    print("[Source 4/4] Scraping Wikipedia Bangkok 50 Districts table...")
    url = "https://en.wikipedia.org/wiki/List_of_districts_of_Bangkok"
    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()

    parser = _WikiTableParser()
    parser.feed(resp.text)

    # Pick the table with >= 50 rows (the 50 districts table)
    target_table = None
    for tbl in parser.tables:
        if len(tbl) >= 48:
            target_table = tbl
            break

    if target_table is None:
        raise RuntimeError("Could not locate Bangkok districts wikitable on Wikipedia")

    rows = []
    for r in target_table[1:]:
        if len(r) < 8:
            continue
        district_en = r[0]
        if not district_en or district_en.lower().startswith("total"):
            continue
        postal_code = r[2]
        thai_name = r[3]
        population = _clean_number(r[4])
        subdistricts = _clean_number(r[5])
        lat = _clean_number(r[6])
        lon = _clean_number(r[7])
        if population is None or lat is None or lon is None:
            continue
        rows.append({
            "district_en": district_en,
            "district_th": thai_name,
            "postal_code": postal_code,
            "population": int(population),
            "subdistricts": int(subdistricts) if subdistricts else None,
            "latitude": lat,
            "longitude": lon,
        })

    df = pd.DataFrame(rows)
    out_path = RAW_EXT_DIR / "bangkok_districts_scraped.csv"
    df.to_csv(out_path, index=False)
    print(f"  -> Scraped {len(df)} Bangkok districts to {out_path.name}")
    return df


def main() -> None:
    print("=== Stage 1: External Data Collection (4 Sources) ===")
    weather = fetch_weather()
    aq = fetch_air_quality()
    pois = fetch_osm_pois()
    districts = scrape_bangkok_districts()

    summary = {
        "weather_rows": len(weather),
        "air_quality_rows": len(aq),
        "osm_pois_rows": len(pois),
        "osm_poi_types": pois["poi_type"].value_counts().to_dict(),
        "bangkok_districts_rows": len(districts),
        "date_range": [START_DATE, END_DATE],
    }
    (RAW_EXT_DIR / "scrape_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("=== Stage 1 Complete ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
