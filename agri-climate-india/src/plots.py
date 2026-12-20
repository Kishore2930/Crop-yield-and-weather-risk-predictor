"""Static matplotlib charts for crop yield evaluation, weather-risk quadrants, and Sentinel-2 NDVI curves."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#f8fafc",
            "axes.edgecolor": "#cbd5e1",
            "axes.grid": True,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
        }
    )


def plot_yield_actual_vs_pred(
    y_true: np.ndarray,
    pred_ridge: np.ndarray,
    pred_gbrt: np.ndarray,
    ridge_r2: float,
    gbrt_r2: float,
    out_path: str | Path,
) -> Path:
    _style()
    fig, ax = plt.subplots(figsize=(7.6, 5.2), dpi=160)
    lo = min(y_true.min(), pred_ridge.min(), pred_gbrt.min()) - 0.05
    hi = max(y_true.max(), pred_ridge.max(), pred_gbrt.max()) + 0.05
    ax.plot([lo, hi], [lo, hi], linestyle=":", color="#64748b", lw=1.5, label="Perfect Prediction")
    ax.scatter(y_true, pred_ridge, alpha=0.8, s=55, color="#94a3b8", edgecolors="#475569", label=f"Ridge Baseline (R²={ridge_r2:.3f})")
    ax.scatter(y_true, pred_gbrt, alpha=0.9, s=60, color="#0f766e", edgecolors="#0d9488", label=f"GBRT (R²={gbrt_r2:.3f})")
    ax.set_title("2025 Held-Out Season: Actual vs. Predicted Yield Ratio")
    ax.set_xlabel("Actual Yield Ratio (vs. District Baseline)")
    ax.set_ylabel("Predicted Yield Ratio")
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_district_risk_matrix(df_2025: pd.DataFrame, out_path: str | Path) -> Path:
    _style()
    fig, ax = plt.subplots(figsize=(8.8, 5.8), dpi=160)
    sc = ax.scatter(
        df_2025["drought_risk_score"],
        df_2025["flood_risk_score"],
        s=110,
        c=df_2025["predicted_yield_ratio"],
        cmap="RdYlGn",
        edgecolors="#1e293b",
        linewidths=0.9,
        alpha=0.92,
    )
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Predicted Yield Ratio")
    ax.axvline(48, color="#dc2626", linestyle="--", lw=1.1, alpha=0.7, label="High Drought Threshold (48)")
    ax.axhline(48, color="#2563eb", linestyle="--", lw=1.1, alpha=0.7, label="High Flood Threshold (48)")

    for _, row in df_2025.iterrows():
        if row["drought_risk_score"] >= 38 or row["flood_risk_score"] >= 38:
            ax.annotate(
                row["district"],
                (row["drought_risk_score"], row["flood_risk_score"]),
                xytext=(5, 4),
                textcoords="offset points",
                fontsize=8.2,
                color="#0f172a",
            )

    ax.set_title("2025 Indian Districts: Drought vs. Flood Weather-Risk Matrix")
    ax.set_xlabel("Drought Risk Score (0–100)")
    ax.set_ylabel("Flood Risk Score (0–100)")
    ax.set_xlim(-2, 102)
    ax.set_ylim(-2, 102)
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_ndvi_profiles(
    monthly_2025: pd.DataFrame,
    districts_to_plot: list[str],
    out_path: str | Path,
) -> Path:
    _style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.2, 6.2), sharex=True, dpi=160)
    palette = ["#0f766e", "#dc2626", "#2563eb", "#d97706"]

    for i, dist in enumerate(districts_to_plot):
        sub = monthly_2025[monthly_2025["district"] == dist].sort_values("month")
        c = palette[i % len(palette)]
        ax1.plot(sub["month"], sub["ndvi"], marker="o", lw=2.0, color=c, label=dist)
        ax2.plot(sub["month"], sub["rainfall_mm"], marker="s", lw=1.8, color=c, label=dist)

    ax1.set_title("Sentinel-2 Monthly NDVI Time-Series (2025)")
    ax1.set_ylabel("NDVI (0–1)")
    ax1.legend(ncol=len(districts_to_plot), loc="upper right", frameon=True, fontsize=8.5)

    ax2.set_title("Monthly Rainfall (mm, 2025)")
    ax2.set_xlabel("Month")
    ax2.set_ylabel("Rainfall (mm)")
    ax2.set_xticks(range(1, 13))
    ax2.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
