"""Annual and origin-aligned tall-building construction."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


import matplotlib

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "inputs"
OUT = ROOT / "results"

TABLES = OUT / "temporal"

END_YEAR = 2025


# Scale-shape classification for the revised spatial analysis.  The first
# dimension is the absolute high-rise footprint (D90); the second is the
# scale-free radial concentration ratio (D50 / D90).  This keeps city size
# separate from the shape of the high-rise distribution.


INK = "#30343A"


REGION_COLORS = {"Global North": "#326CA5", "Global South": "#CA3F45"}
CONTINENT_MARKERS = {
    "North America": "o",
    "Asia": "^",
    "Europe": "s",
    "South America": "D",
    "Oceania": "P",
    "Africa": "X",
}


def configure_plotting() -> None:
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 9.0,
            "axes.titlesize": 9.2,
            "axes.labelsize": 8.7,
            "xtick.labelsize": 7.3,
            "ytick.labelsize": 7.3,
            "legend.fontsize": 7.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#4A4F55",
            "axes.linewidth": 0.65,
            "axes.grid": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def scale_figure_text(fig, factor: float) -> None:
    """Scale every visible text artist after layout is assembled.

    The manuscript figures contain many explicit annotation sizes, so scaling
    the complete artist tree keeps axes, legends, panel labels, and callouts
    consistent without changing the underlying plotted quantities.
    """
    if factor == 1.0:
        return
    for text_artist in fig.findobj(mpl.text.Text):
        current = text_artist.get_fontsize()
        if current is not None and np.isfinite(current):
            text_artist.set_fontsize(float(current) * factor)


def rate_score(values: pd.Series | np.ndarray) -> np.ndarray:
    return 10.0 * np.log10(1.0 + np.asarray(values, dtype=float))


def stock_score(maximum_stock: float):
    denominator = math.log10(1.0 + max(maximum_stock, 1.0))

    def transform(values: pd.Series | np.ndarray) -> np.ndarray:
        return 30.0 * np.log10(1.0 + np.asarray(values, dtype=float)) / denominator

    return transform


def completion_axis_config(
    maximum_value: float, log_scale: bool, raw_ymax: float = 200.0
):
    """Return transform and shared axis settings for annual completions.

    Figure 1B uses five-year-bin means of ``annualized_completions`` and the
    four calendar small multiples use the legacy annual trailing-five-year
    completion intensity.  Both are expressed as completed buildings per year.
    The log version retains the readable ``10 log10(1 + buildings)`` score; the
    unlogged version is a common linear 0–200-building axis .
    Values above the raw ceiling remain in the source tables but are
    clipped in the display for a common comparison scale (the Guangzhou
    five-year mean has a small exceedance).
    """
    if log_scale:
        transformed_max = float(rate_score(maximum_value)) if maximum_value > 0 else 0.0
        ymax = max(25.0, math.ceil(transformed_max / 5.0) * 5.0)
        return rate_score, ymax, 5.0, "Completed buildings per year\n(log-scaled)"

    def identity(values: pd.Series | np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=float)

    return identity, float(raw_ymax), 50.0, "Completed buildings per year"


def build_north_south_figure_inputs(
    panel: pd.DataFrame, aligned: pd.DataFrame, stage: pd.DataFrame
):
    """Prepare the four North/South-only chart-ready panels.

    The calendar panels retain the complete 1900--2025 grid.  Origin-aligned
    panels start at relative year 0 for each city's first completed 100 m+
    building.  Completion-rate panels use the same trailing five-year mean as
    the established calendar panel, with an analogous relative-year rolling
    mean for the origin-aligned view.
    """
    city_region = stage.set_index("city")["global_group"]

    calendar_stock = panel.loc[
        :,
        [
            "city",
            "global_group",
            "year",
            "cumulative_stock",
            "first_building_year",
        ],
    ].copy()

    origin_stock = aligned.loc[
        :,
        [
            "city",
            "relative_year",
            "cumulative_stock",
        ],
    ].copy()
    origin_stock["global_group"] = origin_stock["city"].map(city_region)
    origin_stock = origin_stock.loc[origin_stock["global_group"].notna()].copy()

    calendar_rate = panel.loc[
        :,
        [
            "city",
            "global_group",
            "year",
            "completion_intensity_5y",
            "first_building_year",
        ],
    ].copy()

    origin_rate = panel.loc[
        panel["relative_year"].ge(0),
        [
            "city",
            "global_group",
            "relative_year",
            "annualized_completions",
            "first_building_year",
        ],
    ].copy()
    origin_rate = origin_rate.sort_values(["city", "relative_year"])
    origin_rate["completion_intensity_5y"] = origin_rate.groupby("city", sort=False)[
        "annualized_completions"
    ].transform(lambda values: values.rolling(5, min_periods=1).mean())

    calendar_stock.to_csv(
        TABLES / "manuscript_figure1_north_south_calendar_cumulative_stock.csv",
        index=False,
    )
    origin_stock.to_csv(
        TABLES / "manuscript_figure1_north_south_origin_cumulative_stock.csv",
        index=False,
    )
    calendar_rate.to_csv(
        TABLES / "manuscript_figure1_north_south_calendar_completion_rate.csv",
        index=False,
    )
    origin_rate.to_csv(
        TABLES / "manuscript_figure1_north_south_origin_completion_rate.csv",
        index=False,
    )
    return calendar_stock, origin_stock, calendar_rate, origin_rate


def origin_fit_cutoff(
    group: pd.DataFrame, x_col: str = "relative_year", min_fraction: float = 0.5
):
    """Return the last origin year supported by at least ``min_fraction`` cities."""
    n_cities = int(group["city"].nunique())
    support = group.groupby(x_col)["city"].nunique()
    supported = support.loc[support.ge(n_cities * min_fraction)]
    return int(supported.index.max()) if not supported.empty else None


def draw_support_graded_line(
    ax,
    x: pd.Series | np.ndarray,
    values: pd.Series | np.ndarray,
    support_n: pd.Series | np.ndarray,
    n_cities: int,
    transform,
    color: str,
    linewidth: float,
):
    """Draw a fit line whose style records declining city support.

    ``support_n`` is the number of cities contributing at each origin year.
    The line is opaque solid while at least half of the cities contribute,
    half-transparent solid while 25--50% contribute, and deliberately faint
    dashed below 25% support.  The final tier remains visible for continuity,
    but its low opacity prevents a thinly supported tail from dominating the
    visual impression.
    """
    x_values = np.asarray(x, dtype=float)
    y_values = np.asarray(transform(values), dtype=float)
    support_values = np.asarray(support_n, dtype=float)
    if len(x_values) == 0:
        return
    for i in range(max(1, len(x_values) - 1)):
        if len(x_values) == 1:
            x_seg = x_values
            y_seg = y_values
            support = support_values[0]
        else:
            x_seg = x_values[i : i + 2]
            y_seg = y_values[i : i + 2]
            support = float(np.nanmean(support_values[i : i + 2]))
        missing_fraction = 1.0 - support / max(float(n_cities), 1.0)
        if missing_fraction <= 0.50:
            linestyle, alpha = "-", 1.0
        elif missing_fraction <= 0.75:
            linestyle, alpha = "-", 0.50
        else:
            linestyle, alpha = (0, (3.0, 2.0)), 0.22
        ax.plot(
            x_seg,
            y_seg,
            color=color,
            linewidth=linewidth,
            linestyle=linestyle,
            alpha=alpha,
            zorder=4,
        )


def draw_support_graded_band(
    ax,
    x: pd.Series | np.ndarray,
    lower: pd.Series | np.ndarray,
    upper: pd.Series | np.ndarray,
    support_n: pd.Series | np.ndarray,
    n_cities: int,
    transform,
    color: str,
):
    """Draw a matching, progressively lighter IQR band for an origin fit."""
    x_values = np.asarray(x, dtype=float)
    lower_values = np.asarray(transform(lower), dtype=float)
    upper_values = np.asarray(transform(upper), dtype=float)
    support_values = np.asarray(support_n, dtype=float)
    if len(x_values) < 2:
        return
    for i in range(len(x_values) - 1):
        support = float(np.nanmean(support_values[i : i + 2]))
        missing_fraction = 1.0 - support / max(float(n_cities), 1.0)
        alpha = (
            0.12
            if missing_fraction <= 0.50
            else 0.06
            if missing_fraction <= 0.75
            else 0.03
        )
        ax.fill_between(
            x_values[i : i + 2],
            lower_values[i : i + 2],
            upper_values[i : i + 2],
            color=color,
            alpha=alpha,
            linewidth=0,
            zorder=2,
        )


def panel_label(ax, label: str, x: float = -0.07, y: float = 1.08) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=13.0,
        fontweight="bold",
        ha="left",
        va="top",
    )


def plot_figure1_north_south(
    panel: pd.DataFrame,
    aligned: pd.DataFrame,
    stage: pd.DataFrame,
    global_series: pd.DataFrame,
    annotations: pd.DataFrame,
    text_scale: float = 1.0,
):
    """Plot annual completions, stocks and trajectories aligned to first completion."""
    calendar_stock, origin_stock, calendar_rate, origin_rate = (
        build_north_south_figure_inputs(panel, aligned, stage)
    )
    region_colors = {
        "Global North": REGION_COLORS["Global North"],
        "Global South": REGION_COLORS["Global South"],
    }
    stock_max = float(
        max(
            calendar_stock["cumulative_stock"].max(),
            origin_stock["cumulative_stock"].max(),
        )
    )
    stock_transform = stock_score(stock_max)
    rate_max = float(
        max(
            calendar_rate["completion_intensity_5y"].max(),
            origin_rate["completion_intensity_5y"].max(),
        )
    )
    rate_transform, rate_ymax, rate_tick, rate_ylabel = completion_axis_config(
        rate_max, True
    )

    fig = plt.figure(figsize=(16.5, 13.25))
    outer = fig.add_gridspec(
        3,
        1,
        height_ratios=[2.25, 4.2, 4.2],
        left=0.065,
        right=0.975,
        bottom=0.10,
        top=0.965,
        hspace=0.24,
    )

    top_grid = outer[0].subgridspec(1, 2, width_ratios=[1, 1], wspace=0.18)

    ax = fig.add_subplot(top_grid[0, 0])
    for _, city_data in panel.groupby("city"):
        region = city_data["global_group"].iloc[0]
        ax.plot(
            city_data["year"],
            city_data["completion_intensity_5y"],
            color=REGION_COLORS[region],
            linestyle="-" if region == "Global North" else (0, (3.2, 2.0)),
            linewidth=0.62,
            alpha=0.15,
            zorder=1,
        )
    for region in ["Global North", "Global South"]:
        regional_series = global_series[region].rolling(5, min_periods=1).mean()
        ax.plot(
            global_series["year"],
            regional_series,
            color=REGION_COLORS[region],
            linestyle="-" if region == "Global North" else (0, (3.2, 2.0)),
            linewidth=1.35,
            alpha=0.92,
            zorder=3,
        )
    ax.plot(
        global_series["year"],
        global_series["global_completion_rate"],
        color="#526B78",
        linewidth=2.7,
        zorder=4,
    )
    contexts = [
        (1920, 1929, "1920s\nNew York / Chicago wave", 0.98),
        (1970, 1980, "1970s\nAsia-Pacific integration", 0.86),
        (1990, 2007, "1990s-2000s\nChina-led expansion", 0.82),
        (2008, 2009, "", 0.80),
        (2020, 2022, "2020-22\npandemic slowdown", 0.96),
    ]
    blend = mpl.transforms.blended_transform_factory(ax.transData, ax.transAxes)
    for start, end, label, y in contexts:
        ax.axvspan(start, end, color="#70777F", alpha=0.05, linewidth=0, zorder=0)
        if label:
            ax.text(
                (start + end) / 2,
                y,
                label,
                transform=blend,
                fontsize=5.9,
                fontweight="bold",
                ha="center",
                va="top",
                color="#565D64",
                linespacing=0.95,
            )
    targets = {
        1929: (1930, 112, "left"),
        1974: (1975, 165, "left"),
        2002: (1997.5, 242, "right"),
        2009: (2006.5, 300, "right"),
        2018: (2014, 405, "right"),
    }
    ymax = max(545, float(global_series["global_completion_rate"].max()) * 1.12)
    for row in annotations.itertuples(index=False):
        if int(row.peak_year) >= 2015:
            x_text, y_text, align, textcoords = 2015, 0.69, "right", blend
        else:
            x_text, y_text, align = targets.get(
                int(row.peak_year),
                (
                    int(row.peak_year) + 1,
                    float(row.global_completion_rate) + 0.2 * ymax,
                    "left",
                ),
            )
            textcoords = "data"
        label = (
            f"{int(row.peak_year)} peak\n{row.rank_1_city} · {row.rank_2_city} · {row.rank_3_city}"
            if int(row.peak_year) >= 2015
            else f"{int(row.peak_year)} peak\n{row.rank_1_city}\n{row.rank_2_city}\n{row.rank_3_city}"
        )
        ax.scatter(
            row.peak_year,
            row.global_completion_rate,
            color="#526B78",
            edgecolor="white",
            linewidth=0.7,
            s=29,
            zorder=6,
        )
        ax.annotate(
            label,
            (row.peak_year, row.global_completion_rate),
            xytext=(x_text, y_text),
            textcoords=textcoords,
            fontsize=6.2,
            color=INK,
            ha=align,
            va="center",
            linespacing=0.95,
            arrowprops={"arrowstyle": "-", "color": "#747B82", "linewidth": 0.55},
            bbox={
                "boxstyle": "round,pad=.14",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.86,
            },
            zorder=7,
        )
    ax.set_xlim(1900, END_YEAR)
    ax.set_ylim(0, ymax)
    ax.set_xlabel("Completion year")
    ax.set_ylabel("Completed buildings per year")
    panel_label(ax, "A", x=-0.055, y=1.08)

    # Panel B: first-building year versus 2025 stock.  Point area encodes the
    # stock size, alpha keeps the dense city cloud legible, and dashed grey
    # lines mark the full-sample medians (robust to the very large Guangzhou
    # and Shenzhen inventories).
    ax_scatter = fig.add_subplot(top_grid[0, 1])
    for continent, marker in CONTINENT_MARKERS.items():
        for region in ["Global North", "Global South"]:
            g = stage.loc[stage.continent.eq(continent) & stage.global_group.eq(region)]
            if g.empty:
                continue
            sizes = np.clip(
                14.0 + np.sqrt(g["current_stock_2025"].to_numpy(float)) * 4.0,
                20.0,
                180.0,
            )
            ax_scatter.scatter(
                g["first_building_year"],
                g["current_stock_2025"],
                color=REGION_COLORS[region],
                marker=marker,
                edgecolor="white",
                linewidth=0.50,
                s=sizes,
                alpha=0.72,
                zorder=3,
                label=f"{continent} | {region}",
            )
    labels = set(stage.nlargest(8, "current_stock_2025")["city"])
    labels |= set(stage.nsmallest(3, "first_building_year")["city"])
    for _, row in stage.loc[stage["city"].isin(labels)].iterrows():
        y_value = float(row["current_stock_2025"])
        ax_scatter.annotate(
            row["city"],
            (row["first_building_year"], y_value),
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=5.0,
            color=INK,
            path_effects=[pe.withStroke(linewidth=1.8, foreground="white")],
            zorder=5,
        )
    x_median = float(stage["first_building_year"].median())
    y_median = float(stage["current_stock_2025"].median())
    ax_scatter.axvline(
        x_median, color="#9AA8B1", linestyle="--", linewidth=0.95, zorder=1
    )
    ax_scatter.axhline(
        y_median, color="#9AA8B1", linestyle="--", linewidth=0.95, zorder=1
    )
    ax_scatter.legend(
        handles=encoding_legend(include_median=True),
        frameon=False,
        fontsize=5.9,
        loc="upper right",
        bbox_to_anchor=(0.99, -0.16),
        ncol=5,
        handletextpad=0.30,
        columnspacing=0.75,
        borderaxespad=0,
    )
    ax_scatter.set_xlim(1890, 2018)
    ax_scatter.set_yscale("log")
    scatter_min = max(10.0, float(stage["current_stock_2025"].min()) * 0.65)
    scatter_max = max(1000.0, float(stage["current_stock_2025"].max()) * 1.25)
    ax_scatter.set_ylim(scatter_min, scatter_max)
    ax_scatter.set_xlabel(
        "First completed 100 m+ building year", fontsize=7.7, labelpad=2
    )
    ax_scatter.set_ylabel(
        "2025 tall-building stock (log scale)", fontsize=7.7, labelpad=2
    )
    panel_label(ax_scatter, "B", x=-0.055, y=1.08)

    # Panel C: two calendar cumulative panels above two origin-aligned panels.
    b_grid = outer[1].subgridspec(2, 2, wspace=0.15, hspace=0.43)
    axes_b = []
    for i in range(2):
        for j in range(2):
            axes_b.append(
                fig.add_subplot(b_grid[i, j], sharey=axes_b[0] if axes_b else None)
            )
    b_specs = [
        (calendar_stock, "year", "1900–2025 calendar time"),
        (calendar_stock, "year", "1900–2025 calendar time"),
        (origin_stock, "relative_year", "Years since first completed 100 m+ building"),
        (origin_stock, "relative_year", "Years since first completed 100 m+ building"),
    ]
    origin_fit_cutoffs = {}
    origin_fit_audit_rows = []
    for index, (ax, region) in enumerate(
        zip(axes_b, ["Global North", "Global South", "Global North", "Global South"])
    ):
        data, x_col, x_title = b_specs[index]
        color = region_colors[region]
        group = data.loc[data["global_group"].eq(region)].copy()
        for city, city_data in group.groupby("city"):
            city_data = city_data.sort_values(x_col)
            ax.plot(
                city_data[x_col],
                stock_transform(city_data["cumulative_stock"]),
                color=color,
                linewidth=0.60,
                alpha=0.20,
                zorder=1,
            )
        summary = (
            group.groupby(x_col)["cumulative_stock"]
            .agg(["mean", lambda x: x.quantile(0.25), lambda x: x.quantile(0.75)])
            .reset_index()
        )
        summary.columns = [x_col, "mean", "q1", "q3"]
        if x_col == "relative_year":
            cutoff_25 = origin_fit_cutoff(group, min_fraction=0.25)
            cutoff_75 = origin_fit_cutoff(group, min_fraction=0.75)
            cutoff_50 = origin_fit_cutoff(group, min_fraction=0.50)
            origin_fit_cutoffs[f"C | {region}"] = cutoff_50
            support = (
                group.groupby(x_col)["city"]
                .nunique()
                .reindex(summary[x_col])
                .to_numpy(float)
            )
            draw_support_graded_band(
                ax,
                summary[x_col],
                summary["q1"],
                summary["q3"],
                support,
                int(group["city"].nunique()),
                stock_transform,
                color,
            )
            draw_support_graded_line(
                ax,
                summary[x_col],
                summary["mean"],
                support,
                int(group["city"].nunique()),
                stock_transform,
                color,
                2.65,
            )
            for boundary_fraction, cutoff in (
                (0.75, cutoff_75),
                (0.25, cutoff_25),
                (0.50, cutoff_50),
            ):
                if cutoff is None:
                    continue
                cutoff_row = summary.loc[summary[x_col].eq(cutoff)].iloc[0]
                support_at_cutoff = int(
                    group.loc[group[x_col].eq(cutoff), "city"].nunique()
                )
                cutoff_y = float(stock_transform(cutoff_row["mean"]))
                origin_fit_audit_rows.append(
                    {
                        "panel": "C",
                        "global_group": region,
                        "support_boundary_fraction": boundary_fraction,
                        "support_boundary_label": f"{int(boundary_fraction * 100)}% city support",
                        "last_supported_relative_year": int(cutoff),
                        "support_city_n": support_at_cutoff,
                        "group_city_n": int(group["city"].nunique()),
                        "support_fraction": support_at_cutoff
                        / int(group["city"].nunique()),
                        "fit_y_raw": float(cutoff_row["mean"]),
                        "fit_y_transformed": cutoff_y,
                    }
                )
                if boundary_fraction == 0.75:
                    marker_kwargs = {
                        "linewidth": 1.25,
                        "linestyle": (0, (2.0, 1.4)),
                        "alpha": 0.92,
                        "s": 18,
                    }
                elif boundary_fraction == 0.25:
                    marker_kwargs = {
                        "linewidth": 1.25,
                        "linestyle": (0, (1.2, 2.0)),
                        "alpha": 0.92,
                        "s": 16,
                    }
                else:
                    marker_kwargs = {
                        "linewidth": 1.35,
                        "linestyle": "-",
                        "alpha": 0.95,
                        "s": 22,
                    }
                ax.vlines(
                    cutoff,
                    0,
                    cutoff_y,
                    color=color,
                    linewidth=marker_kwargs["linewidth"],
                    linestyle=marker_kwargs["linestyle"],
                    alpha=0.88,
                    zorder=3,
                )
                if boundary_fraction == 0.75:
                    ax.hlines(
                        cutoff_y,
                        0,
                        cutoff,
                        color=color,
                        linewidth=0.9,
                        linestyle=(0, (2.4, 1.8)),
                        alpha=0.72,
                        zorder=2,
                    )
                ax.scatter(
                    [cutoff],
                    [cutoff_y],
                    color=color,
                    edgecolor="white",
                    linewidth=0.7,
                    s=marker_kwargs["s"],
                    alpha=0.96,
                    zorder=5,
                )
                ax.annotate(
                    f"{int(boundary_fraction * 100)}%",
                    (cutoff, cutoff_y),
                    xytext=(4, 0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=6.0,
                    color=color,
                    fontweight="bold",
                    bbox={
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 0.78,
                        "pad": 0.28,
                    },
                    zorder=6,
                )
        else:
            ax.fill_between(
                summary[x_col],
                stock_transform(summary["q1"]),
                stock_transform(summary["q3"]),
                color=color,
                alpha=0.12,
                linewidth=0,
            )
            latest_year = summary[x_col].max()
            latest_y = float(
                stock_transform(
                    summary.loc[summary[x_col].eq(latest_year), "mean"].iloc[0]
                )
            )
            ax.hlines(
                latest_y,
                1900,
                latest_year,
                color=color,
                linewidth=0.9,
                linestyle=(0, (2.4, 1.8)),
                alpha=0.72,
                zorder=2,
            )
            ax.plot(
                summary[x_col],
                stock_transform(summary["mean"]),
                color=color,
                linewidth=2.65,
                zorder=4,
            )
        if x_col == "year":
            ax.set_xlim(1900, END_YEAR)
            ax.set_xticks([1900, 1940, 1980, 2020])
        else:
            max_rel = int(math.ceil(float(group["relative_year"].max()) / 10.0) * 10)
            ax.set_xlim(0, max_rel)
            ticks = list(np.arange(0, max_rel + 1, 20))
            # On the cumulative-stock origin panels, make all three support
            # boundaries explicit, region-coloured x-axis ticks.
            support_cutoffs = [
                cutoff
                for cutoff in (cutoff_75, cutoff_50, cutoff_25)
                if cutoff is not None
            ]
            if index >= 2:
                ticks = sorted(set(ticks + [int(cutoff) for cutoff in support_cutoffs]))
            ax.set_xticks(ticks)
            tick_labels = ax.set_xticklabels([str(int(tick)) for tick in ticks])
            if index >= 2 and support_cutoffs:
                for tick, tick_label in zip(ticks, tick_labels):
                    if int(tick) in {int(cutoff) for cutoff in support_cutoffs}:
                        tick_label.set_color(color)
                        tick_label.set_fontweight("bold")
                        tick_label.set_fontsize(8.5)
        n_cities = group["city"].nunique()
        # State each regional label once per lower block.  The x-axis carries
        # the time basis, so repeating calendar/origin wording in titles only
        # adds clutter.
        ax.set_title(
            f"{region} (n={n_cities})" if index < 2 else "",
            color=color,
            fontsize=8.5,
            fontweight="bold",
            pad=4,
            linespacing=0.98,
        )
        ax.set_ylim(0, 30)
        ax.set_yticks(np.arange(0, 31, 5))
        ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.set_xlabel(
            x_title if x_col != "year" else "Completion year",
            fontsize=8.0,
            labelpad=1.5,
        )
        if index % 2 == 0:
            ax.set_ylabel("Cumulative tall-building stock\n(log-scaled)")
        else:
            ax.tick_params(labelleft=True)
    panel_label(axes_b[0], "C", x=0.005, y=1.16)

    # Panel D: completed buildings per year, calendar and first-building
    # aligned, with the same trailing-five-year intensity and log transform as
    # the established Figure 1 calendar panels.
    c_grid = outer[2].subgridspec(2, 2, wspace=0.15, hspace=0.43)
    axes_c = []
    for i in range(2):
        for j in range(2):
            axes_c.append(
                fig.add_subplot(c_grid[i, j], sharey=axes_c[0] if axes_c else None)
            )
    c_specs = [
        (calendar_rate, "year", "1900–2025 calendar time"),
        (calendar_rate, "year", "1900–2025 calendar time"),
        (origin_rate, "relative_year", "Years since first completed 100 m+ building"),
        (origin_rate, "relative_year", "Years since first completed 100 m+ building"),
    ]
    events = [
        (1929, 1933, "Great\nDepression"),
        (1939, 1945, "WWII"),
        (1973, 1974, "Oil\ncrisis"),
        (1997, 1998, "Asian\nfinancial crisis"),
        (2008, 2009, "2008"),
        (2020, 2022, "COVID-19"),
    ]
    for index, (ax, region) in enumerate(
        zip(axes_c, ["Global North", "Global South", "Global North", "Global South"])
    ):
        data, x_col, x_title = c_specs[index]
        color = region_colors[region]
        group = data.loc[data["global_group"].eq(region)].copy()
        for city, city_data in group.groupby("city"):
            city_data = city_data.sort_values(x_col)
            ax.plot(
                city_data[x_col],
                rate_transform(city_data["completion_intensity_5y"]),
                color=color,
                linewidth=0.55,
                alpha=0.22,
                zorder=1,
            )
        # Match the established old-figure treatment exactly: the dark group
        # line is the arithmetic mean of city-level five-year intensities at
        # each year/relative year; no five-year binning or median envelope is
        # applied here.
        summary = group.groupby(x_col)["completion_intensity_5y"].mean()
        if x_col == "relative_year":
            cutoff_25 = origin_fit_cutoff(group, min_fraction=0.25)
            cutoff_75 = origin_fit_cutoff(group, min_fraction=0.75)
            cutoff_50 = origin_fit_cutoff(group, min_fraction=0.50)
            origin_fit_cutoffs[f"D | {region}"] = cutoff_50
            support = (
                group.groupby(x_col)["city"]
                .nunique()
                .reindex(summary.index)
                .to_numpy(float)
            )
            draw_support_graded_line(
                ax,
                summary.index,
                summary.values,
                support,
                int(group["city"].nunique()),
                rate_transform,
                color,
                2.45,
            )
            for boundary_fraction, cutoff in (
                (0.75, cutoff_75),
                (0.25, cutoff_25),
                (0.50, cutoff_50),
            ):
                if cutoff is None:
                    continue
                cutoff_y = float(rate_transform(summary.loc[cutoff]))
                support_at_cutoff = int(
                    group.loc[group[x_col].eq(cutoff), "city"].nunique()
                )
                origin_fit_audit_rows.append(
                    {
                        "panel": "D",
                        "global_group": region,
                        "support_boundary_fraction": boundary_fraction,
                        "support_boundary_label": f"{int(boundary_fraction * 100)}% city support",
                        "last_supported_relative_year": int(cutoff),
                        "support_city_n": support_at_cutoff,
                        "group_city_n": int(group["city"].nunique()),
                        "support_fraction": support_at_cutoff
                        / int(group["city"].nunique()),
                        "fit_y_raw": float(summary.loc[cutoff]),
                        "fit_y_transformed": cutoff_y,
                    }
                )
                if boundary_fraction == 0.75:
                    marker_kwargs = {
                        "linewidth": 1.25,
                        "linestyle": (0, (2.0, 1.4)),
                        "alpha": 0.92,
                        "s": 18,
                    }
                elif boundary_fraction == 0.25:
                    marker_kwargs = {
                        "linewidth": 1.25,
                        "linestyle": (0, (1.2, 2.0)),
                        "alpha": 0.92,
                        "s": 16,
                    }
                else:
                    marker_kwargs = {
                        "linewidth": 1.35,
                        "linestyle": "-",
                        "alpha": 0.95,
                        "s": 22,
                    }
                ax.vlines(
                    cutoff,
                    0,
                    cutoff_y,
                    color=color,
                    linewidth=marker_kwargs["linewidth"],
                    linestyle=marker_kwargs["linestyle"],
                    alpha=0.88,
                    zorder=3,
                )
                if boundary_fraction == 0.75:
                    ax.hlines(
                        cutoff_y,
                        0,
                        cutoff,
                        color=color,
                        linewidth=0.9,
                        linestyle=(0, (2.4, 1.8)),
                        alpha=0.72,
                        zorder=2,
                    )
                ax.scatter(
                    [cutoff],
                    [cutoff_y],
                    color=color,
                    edgecolor="white",
                    linewidth=0.7,
                    s=marker_kwargs["s"],
                    alpha=0.96,
                    zorder=5,
                )
                ax.annotate(
                    f"{int(boundary_fraction * 100)}%",
                    (cutoff, cutoff_y),
                    xytext=(4, 0),
                    textcoords="offset points",
                    ha="left",
                    va="center",
                    fontsize=6.0,
                    color=color,
                    fontweight="bold",
                    bbox={
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 0.78,
                        "pad": 0.28,
                    },
                    zorder=6,
                )
        else:
            latest_year = summary.index.max()
            latest_y = float(rate_transform(summary.loc[latest_year]))
            ax.hlines(
                latest_y,
                1900,
                latest_year,
                color=color,
                linewidth=0.9,
                linestyle=(0, (2.4, 1.8)),
                alpha=0.72,
                zorder=2,
            )
            ax.plot(
                summary.index,
                rate_transform(summary.values),
                color=color,
                linewidth=2.45,
                zorder=4,
            )
        if x_col == "year":
            ax.set_xlim(1900, END_YEAR)
            ax.set_xticks([1900, 1940, 1980, 2020])
            for start, end, label in events:
                ax.axvspan(
                    start, end, color="#777E85", alpha=0.055, linewidth=0, zorder=0
                )
                if index == 0:
                    ax.text(
                        (start + end) / 2,
                        0.95,
                        label,
                        transform=mpl.transforms.blended_transform_factory(
                            ax.transData, ax.transAxes
                        ),
                        fontsize=6.7,
                        ha="center",
                        va="top",
                        color="#5B6269",
                        linespacing=0.9,
                    )
        else:
            max_rel = int(math.ceil(float(group["relative_year"].max()) / 10.0) * 10)
            ax.set_xlim(0, max_rel)
            ticks = list(np.arange(0, max_rel + 1, 20))
            support_cutoffs = [
                cutoff
                for cutoff in (cutoff_75, cutoff_50, cutoff_25)
                if cutoff is not None
            ]
            ticks = sorted(set(ticks + [int(cutoff) for cutoff in support_cutoffs]))
            ax.set_xticks(ticks)
            tick_labels = ax.set_xticklabels([str(int(tick)) for tick in ticks])
            for tick, tick_label in zip(ticks, tick_labels):
                if int(tick) in {int(cutoff) for cutoff in support_cutoffs}:
                    tick_label.set_color(color)
                    tick_label.set_fontweight("bold")
                    tick_label.set_fontsize(8.5)
        n_cities = group["city"].nunique()
        ax.set_title(
            f"{region} (n={n_cities})" if index < 2 else "",
            color=color,
            fontsize=8.5,
            fontweight="bold",
            pad=4,
            linespacing=0.98,
        )
        ax.set_ylim(0, rate_ymax)
        ax.set_yticks(np.arange(0, rate_ymax + rate_tick * 0.5, rate_tick))
        ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.set_xlabel(
            x_title if x_col != "year" else "Completion year",
            fontsize=8.0,
            labelpad=1.5,
        )
        if index % 2 == 0:
            ax.set_ylabel(rate_ylabel)
        else:
            ax.tick_params(labelleft=True)
    panel_label(axes_c[0], "D", x=0.005, y=1.16)

    pd.DataFrame(origin_fit_audit_rows).to_csv(
        TABLES / "manuscript_figure1_north_south_origin_fit_cutoffs.csv", index=False
    )

    scale_figure_text(fig, text_scale)
    return fig


def encoding_legend(include_median=False):
    h = [
        Patch(facecolor=REGION_COLORS[g], edgecolor="none", label=g)
        for g in REGION_COLORS
    ]
    h.append(Line2D([], [], color="#526B78", lw=1.8, label="Global total"))
    h += [
        Line2D(
            [],
            [],
            marker=mark,
            ls="",
            color="#68727A",
            markersize=5.8,
            label="Oceania (Australia)" if co == "Oceania" else co,
        )
        for co, mark in CONTINENT_MARKERS.items()
    ]
    if include_median:
        h.append(Line2D([], [], color="#9AA8B1", ls="--", label="Sample median"))
    return h


def build_temporal_inputs(buildings: pd.DataFrame, cities: pd.DataFrame):
    years = np.arange(1900, END_YEAR + 1)
    city_meta = cities.set_index("city")
    rows = []
    aligned_rows = []
    for city, g in buildings.groupby("city_unit"):
        if city not in city_meta.index:
            continue
        counts = (
            g.groupby("analysis_year").size().reindex(years, fill_value=0).astype(float)
        )
        intensity = counts.rolling(5, min_periods=1).mean()
        pre_count = int((g["analysis_year"] < years.min()).sum())
        cumulative = pre_count + counts.cumsum()
        first_year = int(city_meta.loc[city, "first_highrise_year"])
        group = str(city_meta.loc[city, "temporal_type"])
        region = str(city_meta.loc[city, "global_group"])
        for year, count in counts.items():
            rows.append(
                {
                    "city": city,
                    "year": int(year),
                    "global_group": region,
                    "temporal_cohort": group,
                    "annualized_completions": float(count),
                    "completion_intensity_5y": float(intensity.loc[year]),
                    "cumulative_stock": float(cumulative.loc[year]),
                    "first_building_year": first_year,
                    "relative_year": int(year) - first_year,
                }
            )
        after = (
            g.groupby("analysis_year")
            .size()
            .reindex(np.arange(first_year, END_YEAR + 1), fill_value=0)
        )
        for rel, value in after.cumsum().items():
            aligned_rows.append(
                {
                    "city": city,
                    "relative_year": int(rel - first_year),
                    "cumulative_stock": float(value),
                    "temporal_cohort": group,
                }
            )
    panel = pd.DataFrame(rows)
    aligned = pd.DataFrame(aligned_rows)
    annual = panel.groupby(["year", "global_group"], as_index=False)[
        "annualized_completions"
    ].sum()
    global_series = (
        annual.pivot(
            index="year", columns="global_group", values="annualized_completions"
        )
        .fillna(0)
        .reindex(years, fill_value=0)
    )
    global_series["global_completion_rate"] = (
        global_series.sum(axis=1).rolling(5, min_periods=1).mean()
    )
    global_series = global_series.reset_index().rename(columns={"index": "year"})

    stage_rows = []
    for city, g in panel.groupby("city"):
        meta = city_meta.loc[city]
        stage_rows.append(
            {
                "city": city,
                "global_group": meta["global_group"],
                "temporal_cohort": meta["temporal_type"],
                "first_building_year": int(meta["first_highrise_year"]),
                "recent_annual_rate": float(meta["recent_activity_2021_2025_mean"]),
                "historical_peak_5y_rate": float(g["completion_intensity_5y"].max()),
                "current_stock_2025": int(meta["analysis_stock_2025"]),
                "years_since_first_building": int(
                    END_YEAR - meta["first_highrise_year"]
                ),
            }
        )
    stage = pd.DataFrame(stage_rows)

    return panel, aligned, stage, global_series


if __name__ == "__main__":
    TABLES.mkdir(parents=True, exist_ok=True)
    configure_plotting()
    buildings = pd.read_csv(INPUT / "Building_analysis_master.csv", low_memory=False)
    buildings = buildings.loc[buildings.city_in_main_sample.eq(True)]
    cities = pd.read_csv(INPUT / "City_analysis_master.csv")
    cities = cities.loc[cities.include_main_sample.eq(True)].copy()
    geography = pd.read_csv(OUT / "city_groups.csv").set_index("city")
    cities["global_group"] = cities.city.map(geography.global_group)
    panel, aligned, stage, glob = build_temporal_inputs(buildings, cities)
    stage["continent"] = stage.city.map(geography.continent)
    stage["country_std"] = stage.city.map(geography.country_std)
    assert stage.city.is_unique and set(stage.city) == set(cities.city)
    assert stage.current_stock_2025.sum() == len(buildings)
    fig = plot_figure1_north_south(
        panel, aligned, stage, glob, pd.DataFrame(), text_scale=1.5
    )
    fig.canvas.draw()
    a, b, *lower = fig.axes
    assert len(lower) == 8
    for t in list(a.texts):
        if t.get_text() != "A":
            t.remove()
    for ax in [a] + lower:
        for p in list(ax.patches):
            p.remove()
    for ax in lower[4:6]:
        for t in list(ax.texts):
            if t.get_text() not in ["D"]:
                t.remove()
    if b.get_legend():
        b.get_legend().remove()
    legend = fig.legend(
        handles=encoding_legend(True),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        ncol=10,
        frameon=False,
        fontsize=12.0,
        markerscale=1.2,
        handletextpad=0.28,
        columnspacing=0.62,
    )
    fig.canvas.draw()
    legend_box = legend.get_window_extent(fig.canvas.get_renderer()).transformed(
        fig.transFigure.inverted()
    )
    assert legend_box.x0 >= 0 and legend_box.x1 <= 1, legend_box

    phases = [
        (1929, 1933, "Great\nDepression", 0.72, "#D6CBC6"),
        (1939, 1941, "World War II", 0.985, "#D6CBC6"),
        (1973, 1974, "1973–74\nOil shock", 0.71, "#D6CBC6"),
        (1997, 1998, "1997–98\nAsian financial crisis", 0.73, "#D6CBC6"),
        (2008, 2009, "2008–09\nGlobal financial\ncrisis", 0.88, "#D6CBC6"),
        (2020, 2022, "COVID-19", 0.985, "#D6CBC6"),
    ]
    calendar_axes = [a, lower[0], lower[1], lower[4], lower[5]]
    background_colors = {"reference": "#F2F2F2"}
    boundaries = sorted({v for start, end, _, _, _ in phases for v in [start, end]})
    for ax in calendar_axes:
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            mid = (start + end) / 2
            active = [p for p in phases if p[0] <= mid < p[1]]
            if active:
                ax.axvspan(
                    start,
                    end,
                    color=background_colors["reference"],
                    alpha=1,
                    lw=0,
                    zorder=0,
                )
    for start, end, label, y, color in phases:
        a.text(
            (start + end) / 2,
            y,
            label,
            transform=matplotlib.transforms.blended_transform_factory(
                a.transData, a.transAxes
            ),
            fontsize=8.3,
            ha="center",
            va="top",
            color="#50585F",
            linespacing=1.05,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.45, pad=0.5),
        )

    stockmax = float(panel.cumulative_stock.max())
    stock_transform = stock_score(stockmax)
    for i, ax in enumerate(lower):
        if i < 4:
            ticks = [0, 1, 10, 100, 1000]
            positions = stock_transform(np.array(ticks))
            ax.set_yticks(positions, [str(v) for v in ticks])
            ax.set_ylabel("Cumulative stock" if i % 2 == 0 else "", fontsize=12)
        else:
            ticks = [0, 1, 5, 20, 100]
            positions = rate_score(np.array(ticks))
            mask = positions <= ax.get_ylim()[1]
            ax.set_yticks(positions[mask], [str(v) for v, k in zip(ticks, mask) if k])
            ax.set_ylabel("Annual completions" if i % 2 == 0 else "", fontsize=12)
        if i in [2, 3, 6, 7]:
            ax.set_xlabel("Years since first completion", fontsize=11)
        ax.yaxis.labelpad = 7
    a.set_ylabel("Annual completions", fontsize=12)
    b.set_ylabel("2025 stock", fontsize=12)
    b.set_xlabel("First recorded 100 m completion year", fontsize=11)
    cutoffs = pd.read_csv(
        TABLES / "manuscript_figure1_north_south_origin_fit_cutoffs.csv"
    )
    for i in [2, 3, 6, 7]:
        ax = lower[i]
        group = "Global North" if i % 2 == 0 else "Global South"
        cuts = cutoffs.loc[
            cutoffs.global_group.eq(group) & cutoffs.panel.eq("C" if i < 4 else "D"),
            "last_supported_relative_year",
        ].to_list()
        original_ticks = list(ax.get_xticks())
        ticks = [
            v for v in original_ticks if v in cuts or all(abs(v - c) > 2 for c in cuts)
        ]
        ax.set_xticks(ticks, [str(int(v)) for v in ticks])
        for v, t in zip(ticks, ax.get_xticklabels()):
            t.set_color(REGION_COLORS[group] if v in cuts else "#222222")
            t.set_fontweight("bold" if v in cuts else "normal")
    letters = {
        t.get_text(): t
        for ax in fig.axes
        for t in ax.texts
        if t.get_text() in ["A", "B", "C", "D"]
    }
    assert set(letters) == set("ABCD")
    positions = {
        k: fig.transFigure.inverted().transform(
            t.get_transform().transform(t.get_position())
        )
        for k, t in letters.items()
    }
    for key, t in letters.items():
        x, y = positions[key]
        x = positions["A"][0] if key in "ACD" else x
        t.set_transform(fig.transFigure)
        t.set_position((x, y))
        t.set_text(key.lower())
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"Figure1.{ext}", dpi=300, facecolor="white")

    plt.close(fig)
