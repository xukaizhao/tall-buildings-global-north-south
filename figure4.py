"""City stock trajectories and regional summaries by relative indicator position."""

from __future__ import annotations

from matplotlib.text import Text
from pathlib import Path
import json
import math

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.axes_grid1.inset_locator import inset_axes


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "inputs"
OUT = ROOT / "results"

FIG = SUPTAB = OUT
FITS = INPUT / "Figure4_selected_city_curve_fits.csv"
PANEL = INPUT / "Figure4_source_panel.csv"
BLUE = "#326CA5"
ORANGE = "#CA3F45"
GROUP_COLOR = {"Global North": BLUE, "Global South": ORANGE}
MODEL_COLOR = {
    "exponential": "#2e9a8a",
    "logistic": "#E0A33A",
    "double_logistic": "#7a2284",
}
MODEL_LABEL = {
    "exponential": "Exponential",
    "logistic": "Logistic",
    "double_logistic": "Double logistic",
}
FUNC_LABEL = {
    "total": "Total",
    "non_residential": "Public",
    "residential": "Residential",
    "mixed_use": "Mixed use",
}
PRED_LABEL = {
    "gdp": "GDP per capita (nominal US$ thousands)",
    "population": "Urban population (millions)",
    "urbanization": "National urbanization rate",
}
PRED_ORDER = ["gdp", "population", "urbanization"]
FUNC_ORDER = ["total", "non_residential", "residential", "mixed_use"]
EXAMPLE_CITY_BY_MODEL = {
    "gdp": {
        "exponential": "Busan",
        "logistic": "Jersey City",
        "double_logistic": "Seattle",
    },
    "population": {
        "exponential": "Buenos Aires",
        "logistic": "Ho Chi Minh City",
        "double_logistic": "Bangkok",
    },
    "urbanization": {
        "exponential": "Las Vegas",
        "logistic": "Hanoi",
        "double_logistic": "Bangkok",
    },
}
MODEL_SHORT = {
    "exponential": "Exponential",
    "logistic": "Logistic",
    "double_logistic": "Double logistic",
}
plt.rcParams.update(
    {
        "axes.edgecolor": "#4A4F55",
        "legend.fontsize": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 8.0,
        "axes.labelsize": 7.0,
        "xtick.labelsize": 6.0,
        "ytick.labelsize": 6.0,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)

plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 8,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "ps.fonttype": 42,
        "savefig.dpi": 450,
    }
)


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


def fitted_stock(
    model: str, x: np.ndarray, params: list[float], y0: float
) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    p = np.asarray(params, dtype=float)
    if model == "exponential":
        return y0 + p[0] * (np.exp(np.clip(p[1] * x, -20, 20)) - 1.0)
    if model == "logistic":
        return y0 + p[0] * (sigmoid(p[1] * (x - p[2])) - sigmoid(p[1] * (0.0 - p[2])))
    return (
        y0
        + p[0] * (sigmoid(p[1] * (x - p[2])) - sigmoid(p[1] * (0.0 - p[2])))
        + p[3] * (sigmoid(p[4] * (x - p[5])) - sigmoid(p[4] * (0.0 - p[5])))
    )


def common_predictor_summary(
    group_rows: pd.DataFrame,
    predictor: str,
    summary_stat: str = "median",
    minimum_city_n: int = 5,
    solid_support_fraction: float = 0.5,
) -> pd.DataFrame:
    """Summarize fitted stock at common actual predictor values, within support.

    This is a city-equal conditional level summary, not a longitudinal city
    trajectory. Statistics are computed on raw building counts before plotting
    log10(S+1). The contributing cohort is retained so line segments can be
    broken when it changes, rather than joining a composition discontinuity.
    """
    import warnings

    domains = {
        "gdp": (0.05, 125.0),
        "population": (0.001, 30.0),
        "urbanization": (0.2, 1.0),
    }
    checkpoints = {
        "gdp": [2.5, 5, 10, 15, 20, 30, 40, 50, 60, 75, 90, 100, 110, 125],
        "population": [0.1, 0.5, 1, 2, 3, 5, 7.5, 10, 15, 20, 25, 30],
        "urbanization": [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0],
    }
    lo, hi = domains[predictor]
    lower = group_rows.xmin_transformed.to_numpy(float)
    upper = group_rows.xmax_transformed.to_numpy(float)
    if predictor == "gdp":
        bounds = np.exp(np.r_[lower, upper]) / 1000.0
    elif predictor == "population":
        bounds = np.r_[lower, upper] / 100.0
    else:
        bounds = np.r_[lower, upper]
    bounds = bounds[(bounds >= lo) & (bounds <= hi)]
    epsilon = (hi - lo) * 1e-7
    xx = np.unique(
        np.clip(
            np.r_[
                np.linspace(lo, hi, 1201),
                checkpoints[predictor],
                bounds - epsilon,
                bounds,
                bounds + epsilon,
            ],
            lo,
            hi,
        )
    )
    # Merge floating-point duplicates such as 0.6 and 0.6000000000000001.
    xx = np.unique(np.round(xx, 12))
    transformed = (
        np.log(xx * 1000.0)
        if predictor == "gdp"
        else xx * (100.0 if predictor == "population" else 1.0)
    )
    values = []
    for row in group_rows.itertuples(index=False):
        u = (transformed - float(row.xmin_transformed)) / (
            float(row.xmax_transformed) - float(row.xmin_transformed)
        )
        supported = (u >= -1e-12) & (u <= 1.0 + 1e-12)
        stock = fitted_stock(
            row.selected_model,
            np.clip(u, 0, 1),
            json.loads(row.params_json),
            float(row.first_observed_stock),
        )
        values.append(np.where(supported, np.maximum(stock, 0.0), np.nan))
    stockmat = np.asarray(values)
    present = np.isfinite(stockmat)
    count = present.sum(axis=0)
    support = count / len(group_rows)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        q25, median, q75 = np.nanquantile(stockmat, [0.25, 0.5, 0.75], axis=0)
        mean = np.nanmean(stockmat, axis=0)
    estimate = mean if summary_stat == "mean" else median
    same_cohort = np.r_[False, np.all(present[:, 1:] == present[:, :-1], axis=0)]
    cohort_run = np.cumsum(~same_cohort)
    return pd.DataFrame(
        {
            "predictor": predictor,
            "building_function": str(group_rows.function.iloc[0]),
            "group": str(group_rows.global_group.iloc[0]),
            "plot_x": xx,
            "predictor_value": xx
            * (
                1000.0
                if predictor == "gdp"
                else 1_000_000.0
                if predictor == "population"
                else 1.0
            ),
            "predictor_unit": {
                "gdp": "nominal USD per person",
                "population": "persons",
                "urbanization": "fraction",
            }[predictor],
            "median_stock": median,
            "mean_stock": mean,
            "q25_stock": q25,
            "q75_stock": q75,
            "summary_stock": estimate,
            "plot_log_stock": np.log10(estimate + 1.0),
            "supporting_city_n": count,
            "eligible_city_n": len(group_rows),
            "support_fraction": support,
            "displayed": count >= minimum_city_n,
            "line_style": np.where(
                support >= solid_support_fraction, "solid", "dashed"
            ),
            "cohort_run": cohort_run,
            "cohort_changed": ~same_cohort,
            "summary_method": "equal-city median fitted stock at the same actual predictor value"
            if summary_stat == "median"
            else "equal-city mean fitted stock at the same actual predictor value",
        }
    )


def plot_common_predictor_summary(ax, table: pd.DataFrame, color: str) -> None:
    """Draw supported cohorts with gaps where the contributing cities change."""
    for _, run in table.groupby("cohort_run", sort=False):
        if len(run) < 2 or not bool(run.displayed.iloc[0]):
            continue
        ax.fill_between(
            run.plot_x.to_numpy(),
            np.log10(run.q25_stock.to_numpy() + 1.0),
            np.log10(run.q75_stock.to_numpy() + 1.0),
            color=color,
            alpha=0.10,
            lw=0,
            zorder=2,
        )
        ax.plot(
            run.plot_x,
            run.plot_log_stock,
            color=color,
            lw=2.0,
            ls="-" if run.line_style.iloc[0] == "solid" else (0, (4, 2.5)),
            zorder=4,
        )


def build_figure4(
    summary_stat: str = "median", summary_basis: str = "aligned_positions"
) -> pd.DataFrame:
    if summary_stat not in {"median", "mean"}:
        raise ValueError("summary_stat must be 'median' or 'mean'")
    if summary_basis not in {
        "common_predictor",
        "aligned_positions",
        "legacy_aligned_positions",
    }:
        raise ValueError("summary_basis must be aligned_positions or common_predictor")
    fits = pd.read_csv(FITS, encoding="utf-8-sig")
    all_candidate_fits = pd.read_csv(
        INPUT / "Figure4_all_candidate_curve_fits.csv", encoding="utf-8-sig"
    )
    panel = pd.read_csv(PANEL, encoding="utf-8-sig")
    panel = panel[panel.year.between(1960, 2024)].copy()
    predictor_cols = {
        "gdp": "gdp_per_capita_usd",
        "population": "population_10k",
        "urbanization": "national_urbanization",
    }
    source_flag_cols = {
        "gdp": "gdp_exact_year",
        "population": "population_exact_year",
        "urbanization": "urbanization_exact_year",
    }
    source_range_labels = {
        "gdp": lambda lo, hi: f"US${lo / 1000:.1f}–{hi / 1000:.1f}k",
        "population": lambda lo, hi: f"{lo / 100:.1f}–{hi / 100:.1f} million",
        "urbanization": lambda lo, hi: f"{lo:.0%}–{hi:.0%}",
    }
    all_summary = []
    common_summary_rows = []
    example_rows = []
    fig = plt.figure(figsize=(13.2, 12.8))
    gs = fig.add_gridspec(
        5,
        3,
        left=0.11,
        right=0.985,
        top=0.935,
        bottom=0.085,
        height_ratios=[0.82, 1, 1, 1, 1],
        wspace=0.19,
        hspace=0.16,
    )

    # The first row contains nine separate city examples, three per indicator.
    # Display the examples on their actual predictor scales. The fitted
    # functions are still evaluated on the normalized coordinate used during
    # estimation, then mapped back to the original predictor units.
    example_axes = {}
    for j, predictor in enumerate(PRED_ORDER):
        subgs = gs[0, j].subgridspec(1, 3, wspace=0.22)
        header = {
            "gdp": "GDP per capita",
            "population": "Urban population",
            "urbanization": "National urbanization rate",
        }[predictor]
        for k, model in enumerate(["exponential", "logistic", "double_logistic"]):
            ax = fig.add_subplot(subgs[0, k])
            example_axes[(predictor, model)] = ax
            ax.set_box_aspect(1)
            ax.text(
                -0.19,
                1.18,
                "abc"[j],
                transform=ax.transAxes,
                fontsize=12.5,
                fontweight="bold",
                va="top",
            ) if k == 0 else None
            city = EXAMPLE_CITY_BY_MODEL[predictor][model]
            rmatch = fits[
                (fits.city == city)
                & (fits.function == "total")
                & (fits.predictor == predictor)
            ]
            if len(rmatch) != 1:
                raise ValueError(
                    f"Expected one selected total-stock fit for {city} / {predictor}; found {len(rmatch)}"
                )
            r = rmatch.iloc[0]
            if str(r.selected_model) != model:
                raise ValueError(
                    f"{city} was selected as {r.selected_model}, not {model}, for {predictor}"
                )

            xcol = predictor_cols[predictor]
            flagcol = source_flag_cols[predictor]
            obs = panel[
                panel.city.eq(city)
                & panel.year.between(int(r.first_year), int(r.last_year))
            ].copy()
            exact = (
                obs[flagcol]
                .fillna(False)
                .astype(str)
                .str.lower()
                .isin(["true", "1", "yes"])
            )
            if predictor == "population":
                period_proxy = obs.get(
                    "population_tier", pd.Series(index=obs.index, dtype=object)
                ).eq("flat_source_proxy") & obs.get(
                    "population_boundary", pd.Series(index=obs.index, dtype=object)
                ).fillna("").str.contains("非逐年实测")
                if bool(period_proxy.any()):
                    exact &= pd.to_numeric(obs.year, errors="coerce").mod(5).eq(
                        0
                    ) & obs.year.le(2020)
            obs[xcol] = pd.to_numeric(obs[xcol], errors="coerce")
            obs["stock_total"] = pd.to_numeric(obs["stock_total"], errors="coerce")
            obs = obs[exact & obs[xcol].notna() & obs["stock_total"].notna()]
            if predictor in {"gdp", "population"}:
                obs = obs[obs[xcol].gt(0)]
            raw_observed = obs[xcol].to_numpy(float)
            if len(obs) < 4:
                raise ValueError(
                    f"Too few direct source-year observations for Figure 4 example: {city} / {predictor}"
                )

            xmin, xmax = float(r.xmin_transformed), float(r.xmax_transformed)
            fit_x = np.linspace(0.0, 1.0, 240)
            if predictor == "gdp":
                observed_x = raw_observed / 1000.0
                display_x = np.exp(np.linspace(xmin, xmax, 240)) / 1000.0
                domain_x = (math.exp(xmin) / 1000.0, math.exp(xmax) / 1000.0)
                x_label = "US$1,000s"
            elif predictor == "population":
                # population_10k is stored in units of 10,000 persons.
                observed_x = raw_observed / 100.0
                display_x = np.linspace(xmin, xmax, 240) / 100.0
                domain_x = (xmin / 100.0, xmax / 100.0)
                x_label = "Millions"
            else:
                observed_x = raw_observed * 100.0
                display_x = np.linspace(xmin, xmax, 240) * 100.0
                domain_x = (xmin * 100.0, xmax * 100.0)
                x_label = "%"
            params = json.loads(r.params_json)
            fit_y = np.clip(
                fitted_stock(model, fit_x, params, float(r.first_observed_stock)),
                0,
                None,
            )
            region = str(r.global_group)
            color = MODEL_COLOR[model]
            ax.plot(display_x, fit_y, color=color, lw=1.7, zorder=2)
            ax.scatter(
                observed_x,
                obs.stock_total.to_numpy(float),
                s=6,
                color=color,
                edgecolor="white",
                linewidth=0.3,
                alpha=0.9,
                zorder=3,
            )
            ax.set_title(
                f"{MODEL_SHORT[model]}\n{city}",
                fontsize=7.3,
                pad=3.0,
                color=color,
                fontweight="normal",
            )
            y_max = max(float(np.nanmax(fit_y)), float(obs.stock_total.max()), 1.0)
            ax.set_xlim(*domain_x)
            ax.set_ylim(0, y_max * 1.12)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, pos: f"{x:g}"))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
            ax.yaxis.set_major_formatter(
                plt.FuncFormatter(
                    lambda y, pos: f"{y / 1000:g}k" if y >= 1000 else f"{y:g}"
                )
            )
            ax.grid(color="#D9DEE2", alpha=0.68, lw=0.48)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=7.0, pad=1.6, length=2.1)
            ax.set_xlabel(x_label, fontsize=7.2, labelpad=1.7)
            if k == 0:
                ax.set_ylabel("Stock (buildings)", fontsize=7.2, labelpad=2)
            else:
                ax.set_ylabel("")
                ax.tick_params(axis="y", labelsize=6.6)

            raw_min, raw_max = (
                float(np.nanmin(raw_observed)),
                float(np.nanmax(raw_observed)),
            )
            candidate_scores = all_candidate_fits[
                all_candidate_fits.city.eq(city)
                & all_candidate_fits.function.eq("total")
                & all_candidate_fits.predictor.eq(predictor)
            ].sort_values("bic")
            bic_gap = (
                float(candidate_scores.iloc[1].bic - candidate_scores.iloc[0].bic)
                if len(candidate_scores) > 1
                else np.nan
            )
            example_rows.append(
                {
                    "development_indicator": {
                        "gdp": "GDP per capita",
                        "population": "Urban population",
                        "urbanization": "National urbanization",
                    }[predictor],
                    "model_family": MODEL_LABEL[model],
                    "city": city,
                    "region": region,
                    "fit_annual_values_n": int(r.n_points),
                    "direct_source_year_observations_n": int(len(obs)),
                    "first_year": int(r.first_year),
                    "last_year": int(r.last_year),
                    "source_predictor_min": raw_min,
                    "source_predictor_max": raw_max,
                    "source_predictor_range_label": source_range_labels[predictor](
                        raw_min, raw_max
                    ),
                    "selected_model_bic": float(r.bic),
                    "delta_bic_to_next_candidate": bic_gap,
                    "r_squared_on_annual_fit_series": float(r.r2),
                    "model_selected_by": "model recorded in the selected-fits input",
                }
            )

        left = example_axes[(predictor, "exponential")].get_position().x0
        right = example_axes[(predictor, "double_logistic")].get_position().x1
        max(
            example_axes[(predictor, m)].get_position().y1
            for m in ["exponential", "logistic", "double_logistic"]
        )
        fig.text(
            (left + right) / 2,
            0.941,
            header,
            ha="center",
            va="bottom",
            fontsize=11.0,
            fontweight="bold",
        )
    axes = np.empty((4, 3), dtype=object)
    for i in range(4):
        for j in range(3):
            axes[i, j] = fig.add_subplot(
                gs[i + 1, j], sharey=axes[0, j] if i > 0 else None
            )
    fig.canvas.draw()
    max(
        example_axes[("gdp", m)].get_position().y1
        for m in ["exponential", "logistic", "double_logistic"]
    )
    min(
        example_axes[("gdp", m)].get_position().y0
        for m in ["exponential", "logistic", "double_logistic"]
    )
    main_top = axes[0, 0].get_position().y1
    main_bottom = axes[-1, 0].get_position().y0
    fig.text(
        0.022,
        (main_top + main_bottom) / 2,
        r"Cumulative stock, $\log_{10}(S_t+1)$",
        rotation=90,
        ha="center",
        va="center",
        fontsize=9.8,
    )

    for j, predictor in enumerate(PRED_ORDER):
        for i, function in enumerate(FUNC_ORDER):
            ax = axes[i, j]
            rows = fits[
                (fits.predictor == predictor) & (fits.function == function)
            ].copy()
            for group in ["Global North", "Global South"]:
                group_rows = rows[rows.global_group.eq(group)]
                city_x, city_y, city_stock = [], [], []
                for r in group_rows.itertuples(index=False):
                    xmin, xmax = float(r.xmin_transformed), float(r.xmax_transformed)
                    if predictor == "gdp":
                        x_transformed = np.linspace(xmin, xmax, 160)
                        raw_x = np.exp(x_transformed)
                        plot_x = raw_x / 1000.0
                    else:
                        x_transformed = np.linspace(xmin, xmax, 160)
                        raw_x = x_transformed
                        plot_x = raw_x / 100.0 if predictor == "population" else raw_x
                    xn = (x_transformed - xmin) / (xmax - xmin)
                    params = json.loads(r.params_json)
                    stock = np.clip(
                        fitted_stock(
                            r.selected_model, xn, params, float(r.first_observed_stock)
                        ),
                        0,
                        None,
                    )
                    plot_y = np.log10(stock + 1.0)
                    ax.plot(
                        plot_x,
                        plot_y,
                        color=GROUP_COLOR[group],
                        alpha=0.08,
                        lw=0.68,
                        zorder=1,
                    )
                    city_x.append(plot_x)
                    city_y.append(plot_y)
                    city_stock.append(stock)
                if city_x:
                    if summary_basis == "common_predictor":
                        common = common_predictor_summary(
                            group_rows, predictor, summary_stat
                        )
                        plot_common_predictor_summary(ax, common, GROUP_COLOR[group])
                        common_summary_rows.extend(common.to_dict("records"))
                    else:
                        # Profiles aligned within each city's fitted range.
                        # Paired coordinate medians describe a typical profile;
                        # they are not conditional stock medians at a common x.
                        xmat, ymat = np.vstack(city_x), np.vstack(city_y)
                        aggregate = (
                            np.nanmean if summary_stat == "mean" else np.nanmedian
                        )
                        gx = aggregate(xmat, axis=0)
                        summary = (
                            np.log10(np.nanmean(np.vstack(city_stock), axis=0) + 1.0)
                            if summary_stat == "mean"
                            else aggregate(ymat, axis=0)
                        )
                        q25 = np.nanquantile(ymat, 0.25, axis=0)
                        q75 = np.nanquantile(ymat, 0.75, axis=0)
                        ax.fill_between(
                            gx,
                            q25,
                            q75,
                            color=GROUP_COLOR[group],
                            alpha=0.10,
                            lw=0,
                            zorder=2,
                        )
                        ax.plot(gx, summary, color=GROUP_COLOR[group], lw=2.0, zorder=4)
                    counts = group_rows.selected_model.value_counts()
                    all_summary.append(
                        {
                            "indicator": predictor,
                            "building_function": FUNC_LABEL[function],
                            "group": group,
                            "n_cities": len(group_rows),
                            "exponential_n": int(counts.get("exponential", 0)),
                            "logistic_n": int(counts.get("logistic", 0)),
                            "double_logistic_n": int(counts.get("double_logistic", 0)),
                        }
                    )

            # Inset bars report the fitted family composition in each region.
            ix = inset_axes(
                ax, width="90%", height="16%", loc="upper right", borderpad=0.30
            )
            ix.set_facecolor((1, 1, 1, 0.88))
            for ybar, group in zip([1, 0], ["Global North", "Global South"]):
                gr = rows[rows.global_group.eq(group)]
                n = len(gr)
                ix.text(
                    0.345,
                    ybar,
                    f"{group.replace('Global ', '')} n={n}",
                    ha="right",
                    va="center",
                    fontsize=6.4,
                    color="#30363B",
                )
                left = 0.365
                vc = gr.selected_model.value_counts()
                for model in ["exponential", "logistic", "double_logistic"]:
                    share = float(vc.get(model, 0)) / n if n else 0.0
                    ix.barh(
                        ybar,
                        0.60 * share,
                        left=left,
                        height=0.36,
                        color=MODEL_COLOR[model],
                        edgecolor="none",
                    )
                    left += 0.60 * share
            ix.set_xlim(0, 1.0)
            ix.set_ylim(-0.55, 1.55)
            ix.set_xticks([])
            ix.set_yticks([])
            for spine in ix.spines.values():
                spine.set_visible(False)

            if predictor == "gdp":
                ax.set_xlim(0, 125)
                ax.set_xticks([0, 25, 50, 75, 100, 125])
            elif predictor == "population":
                ax.set_xlim(0, 30)
                ax.set_xticks([0, 5, 10, 15, 20, 25, 30])
            else:
                ax.set_xlim(0.2, 1.0)
                ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
                ax.xaxis.set_major_formatter(
                    plt.FuncFormatter(lambda x, pos: f"{x:.0%}")
                )
            ax.set_ylim(0, 3.55)
            ax.grid(color="#D9DEE2", alpha=0.68, lw=0.5)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=9, pad=2)
            if i == len(FUNC_ORDER) - 1:
                ax.set_xlabel(PRED_LABEL[predictor], fontsize=10.5, labelpad=5)
            if j == 0:
                row_y = (ax.get_position().y0 + ax.get_position().y1) / 2
                fig.text(
                    0.074,
                    row_y,
                    FUNC_LABEL[function],
                    ha="center",
                    va="center",
                    rotation=90,
                    fontsize=10.5,
                )

    group_handles = [
        Line2D(
            [0],
            [0],
            color=BLUE,
            lw=2.2,
            label="North mean" if summary_stat == "mean" else "Global North",
        ),
        Line2D(
            [0],
            [0],
            color=ORANGE,
            lw=2.2,
            label="South mean" if summary_stat == "mean" else "Global South",
        ),
        Patch(facecolor="#7A8891", alpha=0.16, label="Interquartile range"),
    ]
    example_handles = [
        Line2D([0], [0], color="#333333", lw=1.7, label="Selected city fit"),
        Line2D(
            [0],
            [0],
            color="#333333",
            marker="o",
            linestyle="none",
            markersize=3.2,
            label="Observed source-year value",
        ),
    ]
    model_handles = [
        Patch(facecolor=MODEL_COLOR[m], label=MODEL_LABEL[m])
        for m in ["exponential", "logistic", "double_logistic"]
    ]
    all_handles = group_handles + example_handles + model_handles
    fig.legend(
        handles=all_handles,
        loc="lower center",
        bbox_to_anchor=(0.55, 0.018),
        ncol=len(all_handles),
        frameon=False,
        fontsize=8.1,
        handlelength=1.35,
        handletextpad=0.35,
        columnspacing=0.78,
        borderaxespad=0.0,
    )
    suffix = "_mean" if summary_stat == "mean" else ""
    for text in fig.findobj(Text):
        text.set_fontsize(text.get_fontsize() * 1.15)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(
            FIG / f"Figure4_Urban_development_trajectories{suffix}.{ext}",
            bbox_inches="tight",
        )
    plt.close(fig)
    pd.DataFrame(example_rows).to_csv(
        SUPTAB / "Figure4_top_row_city_examples.csv", index=False, encoding="utf-8-sig"
    )
    if common_summary_rows:
        pd.DataFrame(common_summary_rows).to_csv(
            SUPTAB / "Figure4_common_predictor_summary.csv",
            index=False,
            encoding="utf-8-sig",
        )
    return pd.DataFrame(all_summary)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    EXAMPLE_CITY_BY_MODEL["gdp"] = {
        "exponential": "Busan",
        "logistic": "Jersey City",
        "double_logistic": "Seattle",
    }
    composition = build_figure4("median", summary_basis="aligned_positions")
    composition.to_csv(OUT / "curve_family_composition.csv", index=False)
