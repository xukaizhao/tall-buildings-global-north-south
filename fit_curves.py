"""Fit city-specific stock trajectories and select models by BIC."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"

import argparse
import json
import math
import numpy as np
import pandas as pd
from scipy import optimize

PRED = {
    "gdp": "gdp_per_capita_usd",
    "population": "population_10k",
    "urbanization": "national_urbanization",
}


def sigmoid(x):
    return 1 / (1 + np.exp(np.clip(-x, -60, 60)))


FUNCTIONS = ["total", "non_residential", "residential", "mixed_use"]
PREDICTORS = ["gdp", "population", "urbanization"]
FUNCTION_COLUMN = {
    "total": "stock_total",
    "non_residential": "stock_non_residential",
    "residential": "stock_residential",
    "mixed_use": "stock_mixed_use",
}


def interpolate_inside(group: pd.DataFrame) -> pd.DataFrame:
    """Interpolate only between observed values; never extrapolate endpoints."""
    g = group.sort_values("year").copy()
    period_proxy = (
        g.get("population_tier", pd.Series(index=g.index, dtype=object)).eq(
            "flat_source_proxy"
        )
        & g.get("population_boundary", pd.Series(index=g.index, dtype=object))
        .fillna("")
        .str.contains("非逐年实测")
    ).any()
    if period_proxy:
        year = pd.to_numeric(g["year"], errors="coerce")
        p = pd.to_numeric(g["population_10k"], errors="coerce")
        observed = (year.mod(5).eq(0)) & year.le(2020) & p.gt(0)
        anchors = p.where(observed)
        g["population_10k"] = np.exp(
            np.log(anchors).interpolate(method="linear", limit_area="inside")
        )
    for col in ["gdp_per_capita_usd", "population_10k"]:
        s = pd.to_numeric(g[col], errors="coerce")
        positive = s.where(s > 0)
        logged = np.log(positive)
        filled = logged.interpolate(method="linear", limit_area="inside")
        g[col] = np.exp(filled)
    s = pd.to_numeric(g["national_urbanization"], errors="coerce")
    g["national_urbanization"] = s.interpolate(method="linear", limit_area="inside")
    return g


def bic(sse: float, n: int, k: int) -> float:
    return n * math.log(max(sse, 1e-10) / n) + k * math.log(n)


def anchored_model_pred(
    model: str, x: np.ndarray, p: np.ndarray, y0: float
) -> np.ndarray:
    """Monotone growth curves constrained to pass through (x=0, y=y0)."""
    x = np.asarray(x, dtype=float)
    if model == "exponential":
        amplitude, rate = p
        return y0 + amplitude * (np.exp(np.clip(rate * x, -20, 20)) - 1.0)
    if model == "logistic":
        amplitude, rate, midpoint = p
        start = sigmoid(rate * (0.0 - midpoint))
        return y0 + amplitude * (sigmoid(rate * (x - midpoint)) - start)
    amplitude1, rate1, midpoint1, amplitude2, rate2, midpoint2 = p
    start1 = sigmoid(rate1 * (0.0 - midpoint1))
    start2 = sigmoid(rate2 * (0.0 - midpoint2))
    return (
        y0
        + amplitude1 * (sigmoid(rate1 * (x - midpoint1)) - start1)
        + amplitude2 * (sigmoid(rate2 * (x - midpoint2)) - start2)
    )


def fit_anchored_model(model: str, x: np.ndarray, y: np.ndarray):
    """Fit a non-decreasing curve while fixing the first fitted value at y[0]."""
    y0 = float(y[0])
    yr = max(float(np.ptp(y)), 1.0)
    ymax = max(float(y.max()), 10.0)
    if model == "exponential":
        starts = [[max(yr * 0.2, 0.1), 0.5], [max(yr * 0.1, 0.1), 1.5]]
        lo, hi = [0.0, 0.0], [5.0 * ymax, 8.0]
    elif model == "logistic":
        starts = [[max(yr * 1.2, 0.1), 6.0, 0.5], [max(ymax * 1.1, 0.1), 3.0, 0.6]]
        lo, hi = [0.0, 0.05, -0.15], [5.0 * ymax, 30.0, 1.15]
    else:
        starts = [
            [max(yr * 0.45, 0.1), 8.0, 0.30, max(yr * 0.65, 0.1), 8.0, 0.72],
            [max(yr * 0.60, 0.1), 4.0, 0.25, max(yr * 0.60, 0.1), 12.0, 0.75],
        ]
        lo = [0.0, 0.05, -0.10, 0.0, 0.05, -0.10]
        hi = [5.0 * ymax, 35.0, 1.10, 5.0 * ymax, 35.0, 1.10]
    best = None
    for start in starts:
        try:
            fitted = optimize.least_squares(
                lambda params: anchored_model_pred(model, x, params, y0) - y,
                start,
                bounds=(lo, hi),
                max_nfev=5000,
            )
            if model == "double_logistic" and fitted.x[2] >= fitted.x[5]:
                continue
            pred = anchored_model_pred(model, x, fitted.x, y0)
            sse = float(((y - pred) ** 2).sum())
            if best is None or sse < best[0]:
                best = (sse, fitted.x, pred)
        except Exception:
            pass
    return best


def fit_relaxed(q: pd.DataFrame, function: str, predictor: str):
    ycol = FUNCTION_COLUMN[function]
    xcol = PRED[predictor]
    rawx = (
        np.log(q[xcol].to_numpy(float))
        if predictor == "gdp"
        else q[xcol].to_numpy(float)
    )
    if np.unique(rawx).size < 2 or not np.isfinite(np.ptp(rawx)) or np.ptp(rawx) <= 0:
        return None, []
    xmin, xmax = float(rawx.min()), float(rawx.max())
    x = (rawx - xmin) / (xmax - xmin)
    y = q[ycol].to_numpy(float)
    candidates = []
    # Parameter-count-aware minimum observations. At n=4 only the
    # three-parameter exponential can be considered; richer models enter as
    # the observed annual sequence becomes long enough.
    models = []
    if len(q) >= 4:
        models.append("exponential")
    if len(q) >= 5:
        models.append("logistic")
    if len(q) >= 8 and np.unique(x).size >= 7:
        models.append("double_logistic")
    for model in models:
        fitted = fit_anchored_model(model, x, y)
        if fitted is None:
            continue
        sse, params, pred = fitted
        k = len(params)
        score = bic(sse, len(q), k)
        sst = float(((y - y.mean()) ** 2).sum())
        r2 = 1 - sse / sst if sst > 0 else np.nan
        candidates.append(
            {
                "model": model,
                "bic": score,
                "sse": sse,
                "params": params,
                "r2": r2,
                "xmin": xmin,
                "xmax": xmax,
                "n": len(q),
            }
        )
    if not candidates:
        return None, []
    candidates.sort(key=lambda z: z["bic"])
    complexity = {"exponential": 3, "logistic": 4, "double_logistic": 7}
    close = [z for z in candidates if z["bic"] <= candidates[0]["bic"] + 2]
    best = min(close, key=lambda z: complexity[z["model"]])
    return best, candidates


def build_relaxed_models(panel: pd.DataFrame, window: str = "city_specific"):
    """Fit each city over its own source-supported period, or a 1990–2024 sensitivity window."""
    if window not in {"city_specific", "1990_2024"}:
        raise ValueError(f"Unknown trajectory window: {window}")
    d = (
        panel.groupby("city", group_keys=True)
        .apply(interpolate_inside, include_groups=False)
        .reset_index(level=0)
    )
    if "city" not in d.columns:
        raise RuntimeError("City column was lost during interpolation")
    raw_city = {
        city: group.sort_values("year").copy() for city, group in panel.groupby("city")
    }
    exact_column = {
        "gdp": "gdp_exact_year",
        "population": "population_exact_year",
        "urbanization": "urbanization_exact_year",
    }
    selected = []
    audit = []
    fits_all = []
    curves = {}
    for city, g in d.groupby("city"):
        meta = panel[panel.city == city].iloc[0]
        source_g = raw_city[city]
        if window == "1990_2024":
            source_g = source_g[source_g.year.between(1990, 2024)]
        for predictor in PREDICTORS:
            xcol = PRED[predictor]
            for function in FUNCTIONS:
                ycol = FUNCTION_COLUMN[function]
                exact_col = exact_column[predictor]
                exact = (
                    source_g[exact_col]
                    .fillna(False)
                    .astype(str)
                    .str.lower()
                    .isin(["true", "1", "yes"])
                )
                if predictor == "population":
                    period_proxy = source_g.get(
                        "population_tier", pd.Series(index=source_g.index, dtype=object)
                    ).eq("flat_source_proxy") & source_g.get(
                        "population_boundary",
                        pd.Series(index=source_g.index, dtype=object),
                    ).fillna("").str.contains("非逐年实测")
                    if bool(period_proxy.any()):
                        anchor = pd.to_numeric(source_g.year, errors="coerce").mod(
                            5
                        ).eq(0) & source_g.year.le(2020)
                        exact &= anchor
                source_rows = source_g[exact].dropna(subset=[xcol, ycol]).copy()
                if predictor in {"gdp", "population"}:
                    source_rows = source_rows[source_rows[xcol] > 0]
                if source_rows.empty:
                    record = {
                        "city": city,
                        "global_group": meta.global_group,
                        "function": function,
                        "predictor": predictor,
                        "analysis_window": window,
                        "valid_years_before_interpolation": 0,
                        "valid_years_after_interpolation": 0,
                        "interpolated_years_added": 0,
                        "distinct_predictor_values": 0,
                        "building_stock_change": np.nan,
                        "status": "excluded",
                        "exclusion_reason": "no_source_years_in_analysis_window",
                    }
                    audit.append(record)
                    continue
                start_year, end_year = (
                    int(source_rows.year.min()),
                    int(source_rows.year.max()),
                )
                period = g[g.year.between(start_year, end_year)].copy()
                q = period.dropna(subset=[xcol, ycol]).sort_values("year").copy()
                if predictor in {"gdp", "population"}:
                    q = q[q[xcol] > 0]
                record = {
                    "city": city,
                    "global_group": meta.global_group,
                    "function": function,
                    "predictor": predictor,
                    "analysis_window": window,
                    "first_source_year": start_year,
                    "last_source_year": end_year,
                    "valid_years_before_interpolation": len(source_rows),
                    "valid_years_after_interpolation": len(q),
                    "interpolated_years_added": max(0, len(q) - len(source_rows)),
                    "distinct_predictor_values": int(q[xcol].nunique())
                    if len(q)
                    else 0,
                    "building_stock_change": float(q[ycol].iloc[-1] - q[ycol].iloc[0])
                    if len(q)
                    else np.nan,
                }
                if len(q) < 4:
                    record.update(
                        status="excluded", exclusion_reason="fewer_than_4_valid_years"
                    )
                    audit.append(record)
                    continue
                if q[xcol].nunique() < 2:
                    record.update(
                        status="excluded", exclusion_reason="predictor_not_identifiable"
                    )
                    audit.append(record)
                    continue
                best, all_models = fit_relaxed(q, function, predictor)
                if best is None:
                    record.update(
                        status="excluded", exclusion_reason="model_optimization_failed"
                    )
                    audit.append(record)
                    continue
                record.update(status="included", exclusion_reason="")
                audit.append(record)
                selected.append(
                    {
                        "city": city,
                        "global_group": meta.global_group,
                        "country_std": meta.country_std,
                        "function": function,
                        "predictor": predictor,
                        "analysis_window": window,
                        "n_points": len(q),
                        "first_year": int(q.year.min()),
                        "last_year": int(q.year.max()),
                        "selected_model": best["model"],
                        "bic": best["bic"],
                        "r2": best["r2"],
                        "xmin_transformed": best["xmin"],
                        "xmax_transformed": best["xmax"],
                        "first_observed_stock": float(q[ycol].iloc[0]),
                        "fit_is_anchored": True,
                        "params_json": json.dumps(best["params"].tolist()),
                    }
                )
                for fit in all_models:
                    fits_all.append(
                        {
                            "city": city,
                            "function": function,
                            "predictor": predictor,
                            "analysis_window": window,
                            "model": fit["model"],
                            "bic": fit["bic"],
                            "r2": fit["r2"],
                            "selected": fit is best,
                        }
                    )
                xmin_raw, xmax_raw = float(q[xcol].min()), float(q[xcol].max())
                raw = (
                    np.geomspace(xmin_raw, xmax_raw, 140)
                    if predictor in {"gdp", "population"}
                    else np.linspace(xmin_raw, xmax_raw, 140)
                )
                tx = np.log(raw) if predictor == "gdp" else raw
                xn = (tx - best["xmin"]) / (best["xmax"] - best["xmin"])
                first_stock = float(q[ycol].iloc[0])
                pred = np.clip(
                    anchored_model_pred(best["model"], xn, best["params"], first_stock),
                    0,
                    None,
                )
                curves[(function, predictor, city)] = {
                    "x": raw,
                    "y": np.log10(pred + 1.0),
                    "first_stock": first_stock,
                    "first_year": int(q.year.iloc[0]),
                }
    return (
        d,
        pd.DataFrame(selected),
        pd.DataFrame(audit),
        pd.DataFrame(fits_all),
        curves,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    args = parser.parse_args()
    panel = pd.read_csv(args.panel)
    _, fits, eligibility, candidates, _ = build_relaxed_models(panel)
    OUT.mkdir(parents=True, exist_ok=True)
    fits.to_csv(OUT / "curve_fits.csv", index=False)
    eligibility.to_csv(OUT / "curve_eligibility.csv", index=False)
    candidates.to_csv(OUT / "curve_candidates.csv", index=False)
