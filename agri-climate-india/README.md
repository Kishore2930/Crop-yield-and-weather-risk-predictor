# AgriClimate India — Crop Yield & Weather-Risk Predictor

A geospatial and time-series ML project that combines **Sentinel-2 vegetation indices** (`NDVI`, `EVI`, `NDWI`), **rainfall/temperature anomalies**, and **soil health data** across **24 Indian districts** to forecast **crop yield** and score **drought & flood risk**. Includes a standalone **interactive map-based dashboard** (`dashboard/index.html`) that works 100% offline.

> **Data transparency:** The included 2021–2025 district dataset is deterministically simulated from realistic Indian agro-climatic ranges so the full pipeline runs offline with zero API keys. Use `src/connectors/sentinel2_gee_template.py` to pull live `COPERNICUS/S2_SR_HARMONIZED` Sentinel-2 imagery via Google Earth Engine.

## Key Highlights

- **Geospatial & Time-Series Coverage (`src/data_pipeline.py`)**: 24 districts across Tamil Nadu, Punjab, Maharashtra, Uttar Pradesh, Karnataka, Andhra Pradesh, Madhya Pradesh, Assam, and Rajasthan (60 months each, 2021–2025).
- **Zero-Leakage Chronological Validation (`run_pipeline.py`)**: Trains on 2021–2024 and evaluates strictly on the held-out **2025 season**, comparing **Ridge Regression** vs. **Gradient Boosted Regression Trees (GBRT)**.
- **Drought & Flood Risk Engine (`src/features.py`)**: Composite 0–100 drought and flood scores (`Low`, `Moderate`, `High`, `Severe`) combining rainfall anomaly, dry-spell days, heat stress, soil moisture, and `NDWI`, plus automated agronomy advisories.
- **Interactive Map Dashboard (`dashboard/index.html`)**: Clickable India district map with `Drought Risk`, `Flood Risk`, and `Yield Anomaly` toggles, state filtering, monthly Sentinel-2 NDVI + Rainfall SVG time-series, and soil health inspector.

## Quick Start

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -v
python3 run_pipeline.py
```

Open `dashboard/index.html` in any browser to explore the interactive district map. Static evaluation charts are saved in `results/charts/` and full JSON metrics in `results/report.json`.
