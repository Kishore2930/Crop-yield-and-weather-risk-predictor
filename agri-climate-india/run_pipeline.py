"""End-to-end AgriClimate India pipeline: data -> features -> time-series validation -> charts -> map dashboard."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.dashboard_builder import build_map_dashboard
from src.data_pipeline import generate_district_timeseries
from src.features import MODEL_FEATURES, add_agronomic_features
from src.models import (
    GradientBoostedRegressor,
    RidgeRegression,
    StandardScaler,
    regression_metrics,
)
from src.plots import (
    plot_district_risk_matrix,
    plot_ndvi_profiles,
    plot_yield_actual_vs_pred,
)


def main() -> dict[str, Any]:
    t0 = time.perf_counter()
    results_dir = Path("results")
    charts_dir = results_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Generate 5-year monthly + annual dataset for 24 Indian districts
    monthly_df, annual_df = generate_district_timeseries(years=(2021, 2022, 2023, 2024, 2025), seed=42)
    annual_df = add_agronomic_features(annual_df)

    # 2. Strict chronological split (NO temporal leakage): train 2021-2024, test 2025
    train_df = annual_df[annual_df["year"] <= 2024].copy()
    test_df = annual_df[annual_df["year"] == 2025].copy()

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(train_df[MODEL_FEATURES].to_numpy(dtype=float))
    X_te = scaler.transform(test_df[MODEL_FEATURES].to_numpy(dtype=float))
    y_tr = train_df["yield_ratio"].to_numpy(dtype=float)
    y_te = test_df["yield_ratio"].to_numpy(dtype=float)

    # 3. Train Ridge Baseline vs. Gradient Boosted Regression Trees
    ridge = RidgeRegression(alpha=2.0).fit(X_tr, y_tr)
    gbrt = GradientBoostedRegressor(n_estimators=80, learning_rate=0.1, max_depth=3, l2_lambda=1.5).fit(X_tr, y_tr)

    pred_ridge = ridge.predict(X_te)
    pred_gbrt = gbrt.predict(X_te)

    m_ridge = regression_metrics(y_te, pred_ridge)
    m_gbrt = regression_metrics(y_te, pred_gbrt)

    test_df["predicted_yield_ratio"] = np.round(pred_gbrt, 4)
    test_df["predicted_yield_t_ha"] = np.round(test_df["base_yield_t_ha"] * pred_gbrt, 2)

    print(f"Train rows (2021-2024): {len(train_df)} | Test rows (2025): {len(test_df)}")
    print(f"Ridge Baseline -> RMSE={m_ridge['rmse']:.4f}, MAE={m_ridge['mae']:.4f}, R²={m_ridge['r2']:.4f}")
    print(f"GBRT           -> RMSE={m_gbrt['rmse']:.4f}, MAE={m_gbrt['mae']:.4f}, R²={m_gbrt['r2']:.4f}")

    # 4. Generate static report charts
    monthly_2025 = monthly_df[monthly_df["year"] == 2025]
    plot_yield_actual_vs_pred(
        y_te, pred_ridge, pred_gbrt, m_ridge["r2"], m_gbrt["r2"], charts_dir / "yield_actual_vs_pred.png"
    )
    plot_district_risk_matrix(test_df, charts_dir / "district_risk_matrix.png")
    plot_ndvi_profiles(
        monthly_2025,
        ["Thanjavur", "Jaipur", "Kamrup", "Coimbatore"],
        charts_dir / "sentinel2_ndvi_profiles.png",
    )

    # 5. Build interactive map dashboard payload
    districts_payload: list[dict[str, Any]] = []
    for _, row in test_df.sort_values("drought_risk_score", ascending=False).iterrows():
        m_sub = monthly_2025[monthly_2025["district"] == row["district"]].sort_values("month")
        districts_payload.append(
            {
                "district": row["district"],
                "state": row["state"],
                "lat": float(row["lat"]),
                "lon": float(row["lon"]),
                "crop": row["crop"],
                "base_yield_t_ha": float(row["base_yield_t_ha"]),
                "actual_yield_t_ha": float(row["actual_yield_t_ha"]),
                "predicted_yield_t_ha": float(row["predicted_yield_t_ha"]),
                "predicted_yield_ratio": float(row["predicted_yield_ratio"]),
                "total_rainfall_mm": float(row["total_rainfall_mm"]),
                "rainfall_anomaly_pct": float(row["rainfall_anomaly_pct"]),
                "max_monthly_rain_mm": float(row["max_monthly_rain_mm"]),
                "dry_spell_days": int(row["dry_spell_days"]),
                "drought_risk_score": float(row["drought_risk_score"]),
                "drought_tier": row["drought_tier"],
                "flood_risk_score": float(row["flood_risk_score"]),
                "flood_tier": row["flood_tier"],
                "soil_type": row["soil_type"],
                "soil_health_index": float(row["soil_health_index"]),
                "soil_ph": float(row["soil_ph"]),
                "organic_carbon_pct": float(row["organic_carbon_pct"]),
                "nitrogen_kg_ha": float(row["nitrogen_kg_ha"]),
                "mean_soil_moisture_pct": float(row["mean_soil_moisture_pct"]),
                "advisory": row["advisory"],
                "monthly_ndvi": [round(float(x), 3) for x in m_sub["ndvi"].tolist()],
                "monthly_rain": [round(float(x), 1) for x in m_sub["rainfall_mm"].tolist()],
            }
        )

    summary_stats = {
        "n_districts": len(test_df),
        "high_drought_count": int((test_df["drought_risk_score"] >= 48).sum()),
        "high_flood_count": int((test_df["flood_risk_score"] >= 48).sum()),
        "avg_yield_ratio": round(float(test_df["predicted_yield_ratio"].mean()), 3),
        "gbrt_r2": m_gbrt["r2"],
        "gbrt_rmse": m_gbrt["rmse"],
    }

    dash_path = build_map_dashboard(districts_payload, summary_stats, Path("dashboard") / "index.html")
    monthly_df.to_csv(results_dir / "sentinel2_weather_monthly.csv", index=False)
    annual_df.to_csv(results_dir / "district_annual_features.csv", index=False)

    report = {
        "data_note": "Deterministic synthetic Sentinel-2, rainfall, soil, and crop-yield dataset modeled on Indian agro-climatic zones. Use src/connectors/sentinel2_gee_template.py for live satellite ingestion.",
        "split": {
            "train_years": [2021, 2022, 2023, 2024],
            "test_year": 2025,
            "train_rows": len(train_df),
            "test_rows": len(test_df),
        },
        "models": {
            "ridge_baseline": m_ridge,
            "gradient_boosted_trees": m_gbrt,
        },
        "summary": summary_stats,
        "top_drought_districts_2025": [
            {"district": d["district"], "state": d["state"], "score": d["drought_risk_score"], "tier": d["drought_tier"]}
            for d in districts_payload[:5]
        ],
        "top_flood_districts_2025": [
            {"district": d["district"], "state": d["state"], "score": d["flood_risk_score"], "tier": d["flood_tier"]}
            for d in sorted(districts_payload, key=lambda x: x["flood_risk_score"], reverse=True)[:5]
        ],
        "dashboard_path": str(dash_path),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    (results_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved dashboard to {dash_path} and report to results/report.json in {report['runtime_seconds']}s")
    return report


if __name__ == "__main__":
    main()
