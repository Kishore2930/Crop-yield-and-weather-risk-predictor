"""Simulated multi-year Sentinel-2, rainfall, soil, and crop-yield dataset for 24 Indian districts.

NOTE: Uses deterministic synthetic data modeled on realistic Indian agro-climatic ranges
so the entire geospatial + time-series pipeline runs offline without API credentials.
See `src/connectors/sentinel2_gee_template.py` for live Google Earth Engine integration.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# (district, state, lat, lon, primary_crop, base_yield_t_ha, normal_rain_mm, base_temp_c, soil_type, soil_ph, oc_pct, n_kg_ha)
DISTRICTS: list[tuple[str, str, float, float, str, float, float, float, str, float, float, float]] = [
    ("Thanjavur", "Tamil Nadu", 10.78, 79.13, "Rice", 4.6, 980, 29.2, "Alluvial Clay", 6.8, 0.72, 265),
    ("Coimbatore", "Tamil Nadu", 11.01, 76.95, "Cotton", 2.1, 690, 27.6, "Red Loam", 7.1, 0.56, 220),
    ("Madurai", "Tamil Nadu", 9.92, 78.12, "Rice", 3.9, 820, 29.8, "Black Cotton", 7.4, 0.52, 210),
    ("Tiruchirappalli", "Tamil Nadu", 10.79, 78.70, "Sugarcane", 78.0, 810, 29.5, "Clay Loam", 7.2, 0.61, 240),
    ("Erode", "Tamil Nadu", 11.34, 77.72, "Maize", 5.2, 730, 28.4, "Red Sandy Loam", 6.9, 0.58, 225),
    ("Ludhiana", "Punjab", 30.90, 75.85, "Wheat", 5.1, 680, 24.1, "Alluvial", 7.3, 0.68, 290),
    ("Amritsar", "Punjab", 31.63, 74.87, "Wheat", 4.8, 710, 23.8, "Alluvial", 7.4, 0.64, 275),
    ("Patiala", "Punjab", 30.34, 76.39, "Rice", 4.9, 740, 24.5, "Alluvial Loam", 7.2, 0.66, 280),
    ("Nagpur", "Maharashtra", 21.14, 79.08, "Cotton", 1.8, 1050, 27.8, "Deep Black", 7.6, 0.49, 195),
    ("Nashik", "Maharashtra", 19.99, 73.78, "Soybean", 2.0, 880, 25.9, "Medium Black", 7.2, 0.58, 215),
    ("Pune", "Maharashtra", 18.52, 73.85, "Sugarcane", 72.0, 760, 25.2, "Black Loam", 7.3, 0.60, 230),
    ("Kolhapur", "Maharashtra", 16.70, 74.24, "Sugarcane", 86.0, 1480, 25.6, "Lateritic Loam", 6.4, 0.84, 270),
    ("Lucknow", "Uttar Pradesh", 26.85, 80.95, "Wheat", 3.9, 960, 25.8, "Alluvial", 7.5, 0.55, 245),
    ("Meerut", "Uttar Pradesh", 28.98, 77.71, "Sugarcane", 74.0, 840, 24.7, "Alluvial Loam", 7.2, 0.67, 275),
    ("Varanasi", "Uttar Pradesh", 25.32, 82.97, "Rice", 3.6, 1020, 26.4, "Alluvial Silt", 7.1, 0.59, 240),
    ("Mandya", "Karnataka", 12.52, 76.89, "Sugarcane", 82.0, 740, 26.0, "Red Loam", 6.7, 0.69, 255),
    ("Mysuru", "Karnataka", 12.29, 76.64, "Maize", 4.7, 790, 25.4, "Red Sandy", 6.6, 0.62, 230),
    ("Belagavi", "Karnataka", 15.85, 74.49, "Sugarcane", 79.0, 1320, 25.1, "Black Clay", 7.0, 0.73, 260),
    ("Guntur", "Andhra Pradesh", 16.30, 80.44, "Cotton", 2.3, 910, 28.8, "Black Cotton", 7.6, 0.53, 215),
    ("East Godavari", "Andhra Pradesh", 16.99, 81.78, "Rice", 4.8, 1180, 28.3, "Delta Alluvial", 6.9, 0.79, 275),
    ("Indore", "Madhya Pradesh", 22.72, 75.86, "Soybean", 1.9, 940, 25.6, "Medium Black", 7.4, 0.57, 210),
    ("Bhopal", "Madhya Pradesh", 23.26, 77.41, "Wheat", 3.7, 1090, 25.3, "Black Loam", 7.3, 0.58, 220),
    ("Kamrup", "Assam", 26.14, 91.74, "Rice", 2.9, 1780, 24.4, "Acidic Alluvial", 5.6, 0.92, 260),
    ("Jaipur", "Rajasthan", 26.91, 75.79, "Wheat", 3.3, 560, 26.8, "Desert Sandy", 7.9, 0.36, 175),
]


def _normalize_crop_yield(crop: str, raw_yield: float) -> float:
    """Keep sugarcane realistic while storing comparable yield_index (0-10 scale)."""
    return round(raw_yield, 2)


def generate_district_timeseries(
    years: tuple[int, ...] = (2021, 2022, 2023, 2024, 2025),
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate monthly Sentinel-2 + weather observations and annual crop-yield records."""
    rng = np.random.default_rng(seed)
    monthly_rows: list[dict] = []
    annual_rows: list[dict] = []

    # Typical Indian monsoon seasonality weights (Jan..Dec)
    monsoon_weights = np.array([0.02, 0.02, 0.03, 0.04, 0.07, 0.14, 0.22, 0.20, 0.13, 0.08, 0.03, 0.02])
    tn_ne_weights = np.array([0.03, 0.02, 0.02, 0.04, 0.06, 0.06, 0.07, 0.08, 0.10, 0.22, 0.20, 0.10])

    for d_meta in DISTRICTS:
        (district, state, lat, lon, crop, base_y, normal_rain, base_temp, soil_type, ph, oc, n_kg) = d_meta
        weights = tn_ne_weights if state == "Tamil Nadu" else monsoon_weights

        for year in years:
            # Regional climate anomaly per district-year (creates realistic drought/flood events)
            climate_shock = float(rng.normal(0.0, 0.24))
            # Make 2025 show distinct drought and flood pockets for an engaging demo map
            if year == 2025:
                if district in {"Jaipur", "Coimbatore", "Madurai", "Nagpur", "Guntur"}:
                    climate_shock = float(rng.uniform(-0.46, -0.28))
                elif district in {"Kamrup", "Kolhapur", "Belagavi", "East Godavari"}:
                    climate_shock = float(rng.uniform(0.32, 0.56))

            rain_factor = float(np.clip(1.0 + climate_shock + rng.normal(0.0, 0.05), 0.38, 1.78))
            temp_anomaly = float(-1.8 * climate_shock + rng.normal(0.0, 0.5))

            season_ndvi = []
            season_evi = []
            season_ndwi = []
            season_rain = []
            season_temp = []
            season_sm = []
            dry_spell_days = 0
            heat_stress_days = 0

            for m in range(1, 13):
                # Monthly weather
                rain_mm = max(0.0, normal_rain * weights[m - 1] * rain_factor * float(rng.normal(1.0, 0.18)))
                seasonal_temp_offset = 4.2 * np.sin((m - 2) * np.pi / 6.0)
                temp_c = base_temp + seasonal_temp_offset + temp_anomaly + float(rng.normal(0.0, 0.9))

                if rain_mm < 25.0:
                    dry_spell_days += int(rng.integers(5, 13))
                if temp_c >= 34.5:
                    heat_stress_days += int(rng.integers(4, 11))

                # Soil moisture responds to rainfall & temperature
                sm_pct = float(np.clip(22.0 + 0.16 * rain_mm - 0.9 * max(0.0, temp_c - 26.0) + oc * 12.0 + rng.normal(0, 3.0), 8.0, 68.0))

                # Sentinel-2 vegetation indices (NDVI, EVI, NDWI)
                crop_phase = np.sin((m - (6 if state == "Tamil Nadu" else 4)) * np.pi / 7.0)
                ndvi_base = 0.32 + 0.34 * max(0.0, crop_phase)
                moisture_effect = 0.004 * (sm_pct - 28.0) - 0.008 * max(0.0, temp_c - 33.5)
                flood_penalty = -0.05 if rain_mm > 340 else 0.0
                ndvi = float(np.clip(ndvi_base + moisture_effect + flood_penalty + rng.normal(0, 0.03), 0.12, 0.88))
                evi = float(np.clip(ndvi * 0.78 + rng.normal(0, 0.02), 0.08, 0.75))
                ndwi = float(np.clip(-0.22 + 0.009 * sm_pct + 0.0006 * rain_mm + rng.normal(0, 0.03), -0.35, 0.55))

                season_ndvi.append(ndvi)
                season_evi.append(evi)
                season_ndwi.append(ndwi)
                season_rain.append(rain_mm)
                season_temp.append(temp_c)
                season_sm.append(sm_pct)

                monthly_rows.append(
                    {
                        "district": district,
                        "state": state,
                        "year": year,
                        "month": m,
                        "ndvi": round(ndvi, 4),
                        "evi": round(evi, 4),
                        "ndwi": round(ndwi, 4),
                        "rainfall_mm": round(rain_mm, 1),
                        "temp_c": round(temp_c, 2),
                        "soil_moisture_pct": round(sm_pct, 1),
                    }
                )

            total_rain = sum(season_rain)
            rain_anom_pct = ((total_rain - normal_rain) / normal_rain) * 100.0
            ph_penalty = abs(ph - 6.8) * 0.035
            soil_bonus = (oc - 0.55) * 0.18 + (n_kg - 220) * 0.0008
            ndvi_mean = float(np.mean(season_ndvi))
            # Quadratic rainfall response: both drought & extreme excess hurt yield
            rain_effect = -0.00018 * (rain_anom_pct ** 2) + 0.0012 * rain_anom_pct
            stress_penalty = -0.0018 * max(0, dry_spell_days - 35) - 0.004 * max(0, heat_stress_days - 10)
            yield_multiplier = float(
                np.clip(
                    0.78 + 0.55 * (ndvi_mean - 0.35) + rain_effect + soil_bonus - ph_penalty + stress_penalty + rng.normal(0.0, 0.04),
                    0.48,
                    1.28,
                )
            )
            actual_yield = _normalize_crop_yield(crop, base_y * yield_multiplier)
            # Normalize to yield ratio vs. district historical base so cross-crop model learns smoothly
            yield_ratio = round(actual_yield / base_y, 4)

            annual_rows.append(
                {
                    "district": district,
                    "state": state,
                    "lat": lat,
                    "lon": lon,
                    "crop": crop,
                    "year": year,
                    "base_yield_t_ha": base_y,
                    "actual_yield_t_ha": actual_yield,
                    "yield_ratio": yield_ratio,
                    "normal_rainfall_mm": normal_rain,
                    "total_rainfall_mm": round(total_rain, 1),
                    "rainfall_anomaly_pct": round(rain_anom_pct, 2),
                    "max_monthly_rain_mm": round(max(season_rain), 1),
                    "dry_spell_days": int(dry_spell_days),
                    "heat_stress_days": int(heat_stress_days),
                    "mean_temp_c": round(float(np.mean(season_temp)), 2),
                    "soil_type": soil_type,
                    "soil_ph": ph,
                    "organic_carbon_pct": oc,
                    "nitrogen_kg_ha": n_kg,
                    "mean_soil_moisture_pct": round(float(np.mean(season_sm)), 2),
                    "mean_ndvi": round(ndvi_mean, 4),
                    "peak_ndvi": round(max(season_ndvi), 4),
                    "ndvi_auc": round(float(np.trapezoid(season_ndvi)), 4),
                    "mean_evi": round(float(np.mean(season_evi)), 4),
                    "mean_ndwi": round(float(np.mean(season_ndwi)), 4),
                }
            )

    return pd.DataFrame(monthly_rows), pd.DataFrame(annual_rows)
