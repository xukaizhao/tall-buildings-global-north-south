"""Estimate D90 and relative inner density using a reflected Gaussian kernel."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "inputs"
OUT = ROOT / "results"

import numpy as np
import pandas as pd
from scipy.special import ndtr

h = 2.5  # Bandwidth in kilometres.


def density(v, x):
    return (
        np.exp(-0.5 * ((x[:, None] - v[None, :]) / h) ** 2)
        + np.exp(-0.5 * ((x[:, None] + v[None, :]) / h) ** 2)
    ).mean(axis=1) / (h * np.sqrt(2 * np.pi))


def cdf(v, t):
    return float(np.clip(np.mean(ndtr((t - v) / h) + ndtr((t + v) / h) - 1), 0, 1))


def radial_metrics(values):
    radius = float(np.quantile(values, 0.9))
    inner_edge = 0.2 * radius
    inner_mass = cdf(values, inner_edge)
    inner = inner_mass / inner_edge
    outer = (cdf(values, radius) - inner_mass) / (radius - inner_edge)
    return radius, inner / (inner + outer)


if __name__ == "__main__":
    buildings = pd.read_csv(
        INPUT / "Building_analysis_master_corrected_20261012.csv", low_memory=False
    )
    spatial = pd.read_csv(INPUT / "spatial/Figure2_S20_city_classification.csv")
    valid = buildings.loc[
        buildings.city_in_main_sample.eq(True)
        & buildings.distance_valid.eq(True)
        & buildings.distance_km.notna()
        & buildings.city_unit.isin(spatial.city)
    ]
    rows = [
        (city, *radial_metrics(g.distance_km.to_numpy()))
        for city, g in valid.groupby("city_unit")
    ]
    metrics = pd.DataFrame(rows, columns=["city", "D90_km", "S20"])
    metrics["class_id"] = np.where(
        metrics.D90_km.le(metrics.D90_km.median()), 1, 3
    ) + metrics.S20.lt(0.5).astype(int)
    OUT.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(OUT / "radial_metrics.csv", index=False)
