from __future__ import annotations

from pathlib import Path
import math
import numpy as np
import pandas as pd
from scipy import stats

from input_paths import input_csv


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "inputs"
OUT = ROOT / "results/associations"

YCOLS = {
    "Total": "stock_total",
    "Public": "stock_non_residential",
    "Residential": "stock_residential",
    "Mixed use": "stock_mixed_use",
}
XCOLS = {
    "GDP per capita": ("gdp_per_capita_usd", "gdp_exact_year"),
    "Urban population": ("population_10k", "population_exact_year"),
    "National urbanization": ("national_urbanization", "urbanization_exact_year"),
}


def bh(values):
    p = np.asarray(values, dtype=float)
    q = np.full(len(p), np.nan)
    ix = np.flatnonzero(np.isfinite(p))
    if not len(ix):
        return q
    order = ix[np.argsort(p[ix])]
    raw = p[order] * len(order) / np.arange(1, len(order) + 1)
    q[order] = np.minimum.accumulate(raw[::-1])[::-1].clip(0, 1)
    return q


def interpolate_inside(panel):
    parts = []
    for _, g in panel.groupby("city", sort=False):
        g = g.sort_values("year").copy()
        for col in ["gdp_per_capita_usd", "population_10k"]:
            v = pd.to_numeric(g[col], errors="coerce").where(lambda s: s > 0)
            if col == "population_10k":
                tier = g.get(
                    "population_tier", pd.Series(index=g.index, dtype=object)
                ).eq("flat_source_proxy")
                boundary = (
                    g.get("population_boundary", pd.Series(index=g.index, dtype=object))
                    .fillna("")
                    .str.contains("非逐年实测")
                )
                if bool((tier & boundary).any()):
                    anchor = pd.to_numeric(g["year"], errors="coerce").mod(5).eq(0) & g[
                        "year"
                    ].le(2020)
                    v = v.where(anchor)
            g[col] = np.exp(np.log(v).interpolate(method="linear", limit_area="inside"))
        g["national_urbanization"] = pd.to_numeric(
            g["national_urbanization"], errors="coerce"
        ).interpolate(method="linear", limit_area="inside")
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def fit_ols(x, y, extra=None, covariance="HC3"):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    columns = [np.ones(len(x)), x]
    if extra is not None:
        columns.extend(np.asarray(col, dtype=float) for col in extra)
    X = np.column_stack(columns)
    n, k = X.shape
    if n <= k or np.linalg.matrix_rank(X) < k:
        return None
    bread = np.linalg.inv(X.T @ X)
    beta = bread @ X.T @ y
    resid = y - X @ beta
    if covariance == "HC3":
        h = np.einsum("ij,jk,ik->i", X, bread, X).clip(0, 0.999999)
        adj = resid / (1 - h)
        meat = X.T @ (X * (adj**2)[:, None])
    elif covariance == "HAC1":
        score = X * resid[:, None]
        meat = score.T @ score
        lag = 1
        if n > lag:
            gamma = score[lag:].T @ score[:-lag]
            meat += 0.5 * (gamma + gamma.T)  # Bartlett weight at lag 1.
        meat *= n / (n - k)
    else:
        raise ValueError(covariance)
    cov = bread @ meat @ bread
    se = np.sqrt(np.maximum(np.diag(cov), 0))
    df = n - k
    tstat = np.divide(beta, se, out=np.full_like(beta, np.nan), where=se > 0)
    p = 2 * stats.t.sf(np.abs(tstat), df)
    fitted = X @ beta
    rss = float(np.sum((y - fitted) ** 2))
    tss = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - rss / tss if tss > 0 else np.nan
    return {
        "intercept": beta[0],
        "beta": beta[1],
        "beta_se": se[1],
        "beta_p": p[1],
        "df_resid": df,
        "r_squared": r2,
        "n_parameters": k,
        "time_beta": beta[2] if extra is not None else np.nan,
        "time_p": p[2] if extra is not None else np.nan,
    }


def frequency_specs():
    specs = [
        {
            "frequency": "Annual",
            "step": 1,
            "series": "Uniform",
            "years": list(range(1990, 2025)),
            "phase": 0,
        }
    ]
    for step in (2, 3, 4, 5):
        uniform = list(range(1990, 2025, step))
        specs.append(
            {
                "frequency": f"{step}-year",
                "step": step,
                "series": "Uniform",
                "years": uniform,
                "phase": 0,
            }
        )
    specs.append(
        {
            "frequency": "5-year",
            "step": 5,
            "series": "Append 2024",
            "years": [1990, 1995, 2000, 2005, 2010, 2015, 2020, 2024],
            "phase": 0,
        }
    )
    return specs


def min_points_for_span(step):
    # At least six observations, and roughly a 14-year calendar span.
    return max(6, math.ceil(14 / step) + 1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = input_csv(INPUT, "city_year_panel.csv", "City_year_panel_*_cities_*.csv")
    raw = pd.read_csv(path, encoding="utf-8-sig")
    expected_years = set(range(1960, 2025))
    if (
        raw.duplicated(["city", "year"]).any()
        or not raw.groupby("city")
        .year.apply(lambda years: set(years) == expected_years)
        .all()
    ):
        raise ValueError("Expected one observation per city and year from 1960 to 2024")
    filled = interpolate_inside(raw)
    data_modes = {"Observed-only": raw, "Inside-gap interpolation": filled}
    specs = frequency_specs()
    estimates = []
    eligibility = []

    panels_by_mode = {}
    for mode, panel in data_modes.items():
        city_map = {}
        for city, g0 in panel.groupby("city", sort=False):
            g0 = g0.sort_values("year")
            meta = g0.iloc[0]
            xx = {}
            for indicator, (xcol, exact_col) in XCOLS.items():
                values = pd.to_numeric(g0[xcol], errors="coerce").to_numpy(float)
                if indicator in ("GDP per capita", "Urban population"):
                    values = np.log(np.where(values > 0, values, np.nan))
                else:
                    values = values * 100.0
                exact = g0[exact_col].fillna(False).to_numpy(bool)
                xx[indicator] = (values, exact)
            yy = {
                function: pd.to_numeric(g0[ycol], errors="coerce").to_numpy(float)
                for function, ycol in YCOLS.items()
            }
            city_map[city] = {
                "meta": meta,
                "years": g0.year.to_numpy(int),
                "x": xx,
                "y": yy,
            }
        panels_by_mode[mode] = city_map

    for mode, city_map in panels_by_mode.items():
        for spec in specs:
            year_set = set(spec["years"])
            for city, city_data in city_map.items():
                meta = city_data["meta"]
                loc = np.flatnonzero(np.isin(city_data["years"], list(year_set)))
                sample_years = city_data["years"][loc]
                if not len(loc):
                    continue
                for function in YCOLS:
                    y_base = city_data["y"][function][loc]
                    outcome_scales = (
                        ("Stock count", "log1p stock")
                        if spec["frequency"] in ("Annual", "5-year")
                        else ("Stock count",)
                    )
                    for outcome_scale in outcome_scales:
                        y_all = (
                            y_base
                            if outcome_scale == "Stock count"
                            else np.log1p(y_base)
                        )
                        for indicator, (x_all, exact_all) in city_data["x"].items():
                            x = x_all[loc].copy()
                            exact = exact_all[loc]
                            if mode == "Observed-only":
                                x[~exact] = np.nan
                            valid = np.isfinite(x) & np.isfinite(y_all)
                            years = sample_years[valid]
                            xv = x[valid]
                            yv = y_all[valid]
                            exact_v = exact[valid]
                            n = len(years)
                            n_x_unique = int(np.unique(xv).size)
                            n_y_unique = int(np.unique(yv).size)
                            label = {
                                "data_mode": mode,
                                "frequency": spec["frequency"],
                                "series": spec["series"],
                                "phase": spec["phase"],
                                "step_years": spec["step"],
                                "function": function,
                                "indicator": indicator,
                                "outcome_scale": outcome_scale,
                                "city": city,
                                "city_display": meta.get("city_display", city),
                                "city_cn": meta.get("city_cn", ""),
                                "country": meta.country_std,
                                "global_group": meta.global_group,
                            }
                            min_span_n = min_points_for_span(spec["step"])
                            base_reasons = []
                            if n < 6:
                                base_reasons.append("fewer_than_6_complete_points")
                            if n_x_unique < 2:
                                base_reasons.append("predictor_has_less_than_2_values")
                            if n_y_unique < 2:
                                base_reasons.append("stock_has_less_than_2_values")
                            eligibility.append(
                                {
                                    **label,
                                    "n_complete_points": n,
                                    "n_exact_source_points": int(exact_v.sum()),
                                    "n_interpolated_or_proxy_points": int(
                                        (~exact_v).sum()
                                    ),
                                    "minimum_points_for_14y_span": min_span_n,
                                    "n_distinct_predictor_values": n_x_unique,
                                    "n_distinct_stock_values": n_y_unique,
                                    "first_year": int(years.min()) if n else np.nan,
                                    "last_year": int(years.max()) if n else np.nan,
                                    "estimable_min6": not base_reasons,
                                    "estimable_min14y": not base_reasons
                                    and n >= min_span_n,
                                    "ineligibility_reasons": ";".join(base_reasons),
                                }
                            )
                            if base_reasons:
                                continue
                            centered_year = years.astype(float) - years.mean()
                            model_inputs = [
                                ("Level without time trend", xv, yv, None),
                                (
                                    "Level plus linear time trend",
                                    xv,
                                    yv,
                                    [centered_year],
                                ),
                            ]
                            dt = np.diff(years).astype(float)
                            dx = np.diff(xv) / dt
                            dy = np.diff(yv) / dt
                            if (
                                len(dx) >= 5
                                and np.unique(dx).size >= 2
                                and np.unique(dy).size >= 2
                            ):
                                model_inputs.append(
                                    ("Annualized first difference", dx, dy, None)
                                )
                            for model, xx, yy, extra in model_inputs:
                                covariances = ["HC3"]
                                if spec["step"] <= 2:
                                    covariances.append("HAC1")
                                for covariance in covariances:
                                    fit = fit_ols(
                                        xx, yy, extra=extra, covariance=covariance
                                    )
                                    if fit is None:
                                        continue
                                    estimates.append(
                                        {
                                            **label,
                                            "model": model,
                                            "covariance": covariance,
                                            "n_points": len(xx),
                                            "first_year": int(years.min()),
                                            "last_year": int(years.max()),
                                            "n_level_points": int(n),
                                            "minimum_points_for_14y_span": min_span_n,
                                            "eligible_min14y": bool(n >= min_span_n),
                                            "n_exact_source_points": int(exact_v.sum()),
                                            "share_interpolated_or_proxy_points": float(
                                                (~exact_v).mean()
                                            ),
                                            **fit,
                                        }
                                    )

    # Sampling-phase sensitivity: Total stock only, raw scale, interpolated-panel input,
    # no-trend versus linear-trend specification with HC3 errors.
    phase_rows = []
    for step in (2, 3, 4, 5):
        for phase in range(step):
            years_wanted = np.array(
                [yr for yr in range(1990, 2025) if (yr - 1990) % step == phase],
                dtype=int,
            )
            for city, city_data in panels_by_mode["Inside-gap interpolation"].items():
                meta = city_data["meta"]
                loc = np.flatnonzero(np.isin(city_data["years"], years_wanted))
                for indicator, (x_all, exact_all) in city_data["x"].items():
                    x = x_all[loc]
                    exact = exact_all[loc]
                    y = city_data["y"]["Total"][loc]
                    yrs = city_data["years"][loc]
                    valid = np.isfinite(x) & np.isfinite(y)
                    x, y, yrs, exact = x[valid], y[valid], yrs[valid], exact[valid]
                    if len(x) < 6 or np.unique(x).size < 2 or np.unique(y).size < 2:
                        continue
                    min_span_n = min_points_for_span(step)
                    for model, extra in [
                        ("Level without time trend", None),
                        (
                            "Level plus linear time trend",
                            [yrs.astype(float) - yrs.mean()],
                        ),
                    ]:
                        fit = fit_ols(x, y, extra=extra, covariance="HC3")
                        if fit:
                            phase_rows.append(
                                {
                                    "data_mode": "Inside-gap interpolation",
                                    "frequency": f"{step}-year",
                                    "series": f"Phase {phase}",
                                    "phase": phase,
                                    "step_years": step,
                                    "function": "Total",
                                    "indicator": indicator,
                                    "outcome_scale": "Stock count",
                                    "city": city,
                                    "city_display": meta.get("city_display", city),
                                    "city_cn": meta.get("city_cn", ""),
                                    "country": meta.country_std,
                                    "global_group": meta.global_group,
                                    "model": model,
                                    "covariance": "HC3",
                                    "n_points": len(x),
                                    "first_year": int(yrs.min()),
                                    "last_year": int(yrs.max()),
                                    "n_level_points": int(len(x)),
                                    "minimum_points_for_14y_span": min_span_n,
                                    "eligible_min14y": bool(len(x) >= min_span_n),
                                    "n_exact_source_points": int(exact.sum()),
                                    "share_interpolated_or_proxy_points": float(
                                        (~exact).mean()
                                    ),
                                    **fit,
                                }
                            )

    est = pd.DataFrame(estimates)
    family_cols = [
        "data_mode",
        "frequency",
        "series",
        "phase",
        "function",
        "indicator",
        "outcome_scale",
        "model",
        "covariance",
    ]
    est["q_bh_min6"] = np.nan
    for _, ix in est.groupby(family_cols, dropna=False).groups.items():
        est.loc[ix, "q_bh_min6"] = bh(est.loc[ix, "beta_p"].to_numpy())
    est["q_bh_min14y"] = np.nan
    for _, ix in (
        est[est.eligible_min14y].groupby(family_cols, dropna=False).groups.items()
    ):
        est.loc[ix, "q_bh_min14y"] = bh(est.loc[ix, "beta_p"].to_numpy())
    est.to_csv(OUT / "city_level_estimates.csv", index=False, encoding="utf-8-sig")

    def summarize(g, q_column):
        p = pd.to_numeric(g.beta_p, errors="coerce")
        b = pd.to_numeric(g.beta, errors="coerce")
        q = pd.to_numeric(g[q_column], errors="coerce")
        pos = b > 0
        neg = b < 0
        return pd.Series(
            {
                "n_cities_estimable": len(g),
                "positive_beta_n": int(pos.sum()),
                "positive_beta_share": float(pos.mean()) if len(g) else np.nan,
                "positive_p_lt_010_n": int((pos & (p < 0.10)).sum()),
                "positive_p_lt_005_n": int((pos & (p < 0.05)).sum()),
                "positive_p_lt_001_n": int((pos & (p < 0.01)).sum()),
                "positive_q_lt_005_n": int((pos & (q < 0.05)).sum()),
                "negative_p_lt_005_n": int((neg & (p < 0.05)).sum()),
                "negative_q_lt_005_n": int((neg & (q < 0.05)).sum()),
                "median_r_squared": float(
                    pd.to_numeric(g.r_squared, errors="coerce").median()
                ),
                "median_points": float(
                    pd.to_numeric(g.n_points, errors="coerce").median()
                ),
                "median_interpolated_share": float(
                    pd.to_numeric(
                        g.share_interpolated_or_proxy_points, errors="coerce"
                    ).median()
                ),
                "unique_countries_with_positive_q": int(
                    g.loc[pos & (q < 0.05), "country"].nunique()
                ),
            }
        )

    summary_min6 = (
        est.groupby(family_cols, dropna=False)
        .apply(lambda g: summarize(g, "q_bh_min6"), include_groups=False)
        .reset_index()
    )
    summary_min6.to_csv(
        OUT / "city_level_summary_min6_sensitivity.csv",
        index=False,
        encoding="utf-8-sig",
    )
    eligible14 = est[est.eligible_min14y].copy()
    summary = (
        eligible14.groupby(family_cols, dropna=False)
        .apply(lambda g: summarize(g, "q_bh_min14y"), include_groups=False)
        .reset_index()
    )
    summary.to_csv(OUT / "city_level_summary.csv", index=False, encoding="utf-8-sig")

    phase_est = pd.DataFrame(phase_rows)
    phase_family = [
        "frequency",
        "series",
        "phase",
        "function",
        "indicator",
        "model",
        "covariance",
    ]
    phase_est["q_bh_min6"] = np.nan
    for _, ix in phase_est.groupby(phase_family, dropna=False).groups.items():
        phase_est.loc[ix, "q_bh_min6"] = bh(phase_est.loc[ix, "beta_p"].to_numpy())
    phase_est["q_bh_min14y"] = np.nan
    for _, ix in (
        phase_est[phase_est.eligible_min14y]
        .groupby(phase_family, dropna=False)
        .groups.items()
    ):
        phase_est.loc[ix, "q_bh_min14y"] = bh(phase_est.loc[ix, "beta_p"].to_numpy())
    phase_est.to_csv(
        OUT / "sampling_phase_city_estimates.csv", index=False, encoding="utf-8-sig"
    )
    if len(phase_est):
        phase_summary_min6 = (
            phase_est.groupby(phase_family, dropna=False)
            .apply(lambda g: summarize(g, "q_bh_min6"), include_groups=False)
            .reset_index()
        )
        phase_summary_min6.to_csv(
            OUT / "sampling_phase_summary_min6_sensitivity.csv",
            index=False,
            encoding="utf-8-sig",
        )
        phase_summary = (
            phase_est[phase_est.eligible_min14y]
            .groupby(phase_family, dropna=False)
            .apply(lambda g: summarize(g, "q_bh_min14y"), include_groups=False)
            .reset_index()
        )
        phase_summary.to_csv(
            OUT / "sampling_phase_summary.csv", index=False, encoding="utf-8-sig"
        )

    elig = pd.DataFrame(eligibility)
    elig_cols = [
        "data_mode",
        "frequency",
        "series",
        "phase",
        "function",
        "indicator",
        "outcome_scale",
    ]
    elig_summary = (
        elig.groupby(elig_cols, dropna=False)
        .agg(
            n_cities=("city", "nunique"),
            n_estimable_min6=("estimable_min6", "sum"),
            n_estimable_min14y=("estimable_min14y", "sum"),
            median_points=("n_complete_points", "median"),
            median_exact_points=("n_exact_source_points", "median"),
            median_interpolated_or_proxy_points=(
                "n_interpolated_or_proxy_points",
                "median",
            ),
            cities_missing_min6=("estimable_min6", lambda x: int((~x).sum())),
            cities_missing_min14y=("estimable_min14y", lambda x: int((~x).sum())),
        )
        .reset_index()
    )
    elig_summary.to_csv(
        OUT / "eligibility_and_source_coverage.csv", index=False, encoding="utf-8-sig"
    )


if __name__ == "__main__":
    main()
