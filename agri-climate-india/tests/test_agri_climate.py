"""Unit tests for AgriClimate India geospatial crop-yield and weather-risk pipeline."""

from __future__ import annotations

import unittest

from src.data_pipeline import DISTRICTS, generate_district_timeseries
from src.features import MODEL_FEATURES, add_agronomic_features
from src.models import GradientBoostedRegressor, RidgeRegression, StandardScaler, regression_metrics


class TestAgriClimate(unittest.TestCase):
    def setUp(self) -> None:
        self.monthly_df, self.annual_df = generate_district_timeseries(years=(2021, 2022, 2023, 2024, 2025), seed=42)
        self.featured_df = add_agronomic_features(self.annual_df)

    def test_dataset_dimensions_and_ranges(self) -> None:
        self.assertEqual(len(self.annual_df), len(DISTRICTS) * 5)
        self.assertEqual(len(self.monthly_df), len(DISTRICTS) * 5 * 12)
        self.assertTrue((self.monthly_df["ndvi"] >= 0.0).all() and (self.monthly_df["ndvi"] <= 1.0).all())
        self.assertTrue((self.featured_df["drought_risk_score"].between(0, 100)).all())
        self.assertTrue((self.featured_df["flood_risk_score"].between(0, 100)).all())

    def test_chronological_yield_prediction(self) -> None:
        tr = self.featured_df[self.featured_df["year"] <= 2024]
        te = self.featured_df[self.featured_df["year"] == 2025]
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(tr[MODEL_FEATURES].to_numpy(dtype=float))
        X_te = scaler.transform(te[MODEL_FEATURES].to_numpy(dtype=float))
        y_tr = tr["yield_ratio"].to_numpy(dtype=float)
        y_te = te["yield_ratio"].to_numpy(dtype=float)

        ridge = RidgeRegression(alpha=2.0).fit(X_tr, y_tr)
        gbrt = GradientBoostedRegressor(n_estimators=80, learning_rate=0.1, max_depth=3, l2_lambda=1.5).fit(X_tr, y_tr)

        m_r = regression_metrics(y_te, ridge.predict(X_te))
        m_g = regression_metrics(y_te, gbrt.predict(X_te))
        # GBRT captures non-linear drought/flood extremes far better than linear Ridge
        self.assertGreater(m_g["r2"], 0.60)
        self.assertLess(m_g["rmse"], m_r["rmse"])

    def test_drought_and_flood_pockets_separated(self) -> None:
        df_2025 = self.featured_df[self.featured_df["year"] == 2025].set_index("district")
        self.assertGreater(df_2025.loc["Jaipur", "drought_risk_score"], df_2025.loc["Kamrup", "drought_risk_score"])
        self.assertGreater(df_2025.loc["Kamrup", "flood_risk_score"], df_2025.loc["Jaipur", "flood_risk_score"])


if __name__ == "__main__":
    unittest.main()
