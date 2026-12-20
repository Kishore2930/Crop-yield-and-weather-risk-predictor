"""Feature engineering & Flood/Drought weather-risk scoring engine."""

from __future__ import annotations

import numpy as np
import pandas as pd

MODEL_FEATURES: list[str] = [
    "mean_ndvi",
    "peak_ndvi",
    "ndvi_auc",
    "mean_evi",
    "mean_ndwi",
    "rainfall_anomaly_pct",
    "max_monthly_rain_mm",
    "dry_spell_days",
    "heat_stress_days",
    "mean_temp_c",
    "soil_ph",
    "organic_carbon_pct",
    "nitrogen_kg_ha",
    "mean_soil_moisture_pct",
]


def add_agronomic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute composite soil health, drought risk (0-100), and flood risk (0-100) indices."""
    out = df.copy()

    # Soil health index (0-100)
    ph_score = np.clip(100.0 - np.abs(out["soil_ph"] - 6.8) * 32.0, 20.0, 100.0)
    oc_score = np.clip((out["organic_carbon_pct"] / 0.90) * 100.0, 10.0, 100.0)
    n_score = np.clip((out["nitrogen_kg_ha"] / 300.0) * 100.0, 20.0, 100.0)
    out["soil_health_index"] = np.round(0.35 * ph_score + 0.40 * oc_score + 0.25 * n_score, 1)

    # Drought Risk Score (0-100)
    rain_deficit = np.clip((-out["rainfall_anomaly_pct"]) / 55.0, 0.0, 1.0)
    dry_norm = np.clip((out["dry_spell_days"] - 25.0) / 55.0, 0.0, 1.0)
    heat_norm = np.clip((out["heat_stress_days"] - 5.0) / 35.0, 0.0, 1.0)
    sm_deficit = np.clip((30.0 - out["mean_soil_moisture_pct"]) / 20.0, 0.0, 1.0)
    ndwi_deficit = np.clip((0.12 - out["mean_ndwi"]) / 0.35, 0.0, 1.0)

    drought = 100.0 * (
        0.34 * rain_deficit
        + 0.22 * dry_norm
        + 0.16 * heat_norm
        + 0.16 * sm_deficit
        + 0.12 * ndwi_deficit
    )
    out["drought_risk_score"] = np.round(np.clip(drought, 0.0, 100.0), 1)

    # Flood Risk Score (0-100)
    rain_excess = np.clip(out["rainfall_anomaly_pct"] / 60.0, 0.0, 1.0)
    peak_intensity = np.clip((out["max_monthly_rain_mm"] - 160.0) / 320.0, 0.0, 1.0)
    sm_saturation = np.clip((out["mean_soil_moisture_pct"] - 28.0) / 26.0, 0.0, 1.0)
    ndwi_wet = np.clip((out["mean_ndwi"] - 0.10) / 0.32, 0.0, 1.0)

    flood = 100.0 * (
        0.38 * rain_excess
        + 0.30 * peak_intensity
        + 0.20 * sm_saturation
        + 0.12 * ndwi_wet
    )
    out["flood_risk_score"] = np.round(np.clip(flood, 0.0, 100.0), 1)

    def _tier(score: float) -> str:
        if score >= 68:
            return "Severe"
        if score >= 48:
            return "High"
        if score >= 28:
            return "Moderate"
        return "Low"

    out["drought_tier"] = [_tier(s) for s in out["drought_risk_score"]]
    out["flood_tier"] = [_tier(s) for s in out["flood_risk_score"]]

    advisories: list[str] = []
    for _, row in out.iterrows():
        if row["drought_risk_score"] >= 48:
            advisories.append("Deploy micro-irrigation, mulching, and drought-tolerant seed varieties; prioritize PMFBY claim readiness.")
        elif row["flood_risk_score"] >= 48:
            advisories.append("Clear field drainage channels, delay basal fertilizer application, and schedule waterlogging-tolerant cultivars.")
        elif row["soil_health_index"] < 62:
            advisories.append("Enrich soil organic carbon with FYM/green manure and balance nitrogen dosage before sowing.")
        else:
            advisories.append("Maintain standard crop calendar with bi-weekly Sentinel-2 NDVI anomaly checks.")
    out["advisory"] = advisories
    return out
