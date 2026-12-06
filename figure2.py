"""Tall-building footprints, radial density and functional composition."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.interpolate import PchipInterpolator


from matplotlib.transforms import Bbox

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "inputs"
OUT = ROOT / "results"

TABLES = OUT / "spatial"
END_YEAR = 2025


# Scale-shape classification for the revised spatial analysis.  The first
# dimension is the absolute high-rise footprint (D90); the second is the
# scale-free radial concentration ratio (D50 / D90).  This keeps city size
# separate from the shape of the high-rise distribution.

FUNCTION_ORDER = ["non_residential", "residential", "mixed_use", "other"]
FUNCTION_LABELS = {
    "non_residential": "Public",
    "residential": "Residential",
    "mixed_use": "Mixed use",
    "other": "Other",
}
STACK_FUNCTION_ORDER = ["residential", "non_residential", "mixed_use", "other"]

INK = "#30343A"


SCALE_SHAPE_ORDER = [
    "Small footprint × inner-dominant",
    "Small footprint × outer-dominant",
    "Large footprint × inner-dominant",
    "Large footprint × outer-dominant",
]
SCALE_SHAPE_COLORS = dict(
    zip(SCALE_SHAPE_ORDER, ["#3F7196", "#C39A43", "#7D9461", "#C96C49"])
)
SCALE_SHAPE_SHORT = dict(
    zip(
        SCALE_SHAPE_ORDER,
        [
            "I · Small / inner-dominant",
            "II · Small / outer-dominant",
            "III · Large / inner-dominant",
            "IV · Large / outer-dominant",
        ],
    )
)

REGION_COLORS = {"Global North": "#326CA5", "Global South": "#CA3F45"}
CONTINENT_MARKERS = {
    "North America": "o",
    "Asia": "^",
    "Europe": "s",
    "South America": "D",
    "Oceania": "P",
    "Africa": "X",
}
CONTINENT_COLORS = {
    "Asia": "#d46b3d",
    "North America": "#3d79b5",
    "South America": "#b29437",
    "Europe": "#886ab3",
    "Oceania": "#31998e",
    "Africa": "#756751",
}
FUNCTION_COLORS = {
    "residential": "#4B82B5",
    "non_residential": "#D9655B",
    "mixed_use": "#F0CD63",
    "other": "#A5AFB5",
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


def complete_function_shares(
    frame: pd.DataFrame, group_cols: list[str]
) -> pd.DataFrame:
    known = frame.loc[frame["function_type"].isin(FUNCTION_ORDER)].copy()
    counts = (
        known.groupby(group_cols + ["function_type"], as_index=False)
        .size()
        .rename(columns={"size": "building_n"})
    )
    totals = (
        known.groupby(group_cols, as_index=False)
        .size()
        .rename(columns={"size": "known_n"})
    )
    complete = totals.merge(
        pd.DataFrame({"function_type": FUNCTION_ORDER}), how="cross"
    )
    complete = complete.merge(counts, on=group_cols + ["function_type"], how="left")
    complete["building_n"] = complete["building_n"].fillna(0)
    complete["function_share"] = complete["building_n"] / complete["known_n"]
    complete.loc[complete["known_n"].lt(5), "function_share"] = np.nan
    return complete


def build_d90_normalized_function_shares(stock: pd.DataFrame):
    """Summarize classified-use shares in ten bands within each city's D90."""
    distance = stock.loc[
        stock["D90_km"].gt(0)
        & stock["distance_km"].ge(0)
        & stock["distance_km"].le(stock["D90_km"])
    ].copy()
    distance["distance_over_d90"] = distance["distance_km"] / distance["D90_km"]
    distance["normalized_distance_bin_start"] = (
        np.minimum(np.floor(distance["distance_over_d90"] * 10), 9) / 10
    )

    city_shares = complete_function_shares(
        distance,
        ["spatial_quadrant", "city_unit", "normalized_distance_bin_start"],
    )
    band_labels = {i / 10: f"{i * 10}–{(i + 1) * 10}% of D90" for i in range(10)}
    city_shares["normalized_distance_band"] = city_shares[
        "normalized_distance_bin_start"
    ].map(band_labels)
    supported = city_shares.loc[city_shares["known_n"].ge(5)].copy()

    def summarize(group_cols: list[str]) -> pd.DataFrame:
        summary = supported.groupby(group_cols + ["function_type"], as_index=False).agg(
            mean_share=("function_share", "mean"),
            city_n=("city_unit", "nunique"),
            classified_building_n=("known_n", "sum"),
            function_building_n=("building_n", "sum"),
        )
        summary["normalized_distance_band"] = summary[
            "normalized_distance_bin_start"
        ].map(band_labels)
        return summary

    all_city_summary = summarize(["normalized_distance_bin_start"])
    group_summary = summarize(["spatial_quadrant", "normalized_distance_bin_start"])
    return city_shares, all_city_summary, group_summary


def smooth_xy(x_values, y_values, lower=None, upper=None, points=220):
    frame = (
        pd.DataFrame({"x": x_values, "y": y_values})
        .dropna()
        .groupby("x", as_index=False)["y"]
        .mean()
        .sort_values("x")
    )
    if len(frame) < 2:
        return frame["x"].to_numpy(float), frame["y"].to_numpy(float)
    x = frame["x"].to_numpy(float)
    y = frame["y"].to_numpy(float)
    dense = np.linspace(x.min(), x.max(), points)
    smoothed = pd.Series(y).rolling(3, center=True, min_periods=1).mean().to_numpy()
    fitted = PchipInterpolator(x, smoothed)(dense)
    if lower is not None:
        fitted = np.maximum(fitted, lower)
    if upper is not None:
        fitted = np.minimum(fitted, upper)
    return dense, fitted


def draw_stacked_function_share_step(
    ax,
    frame: pd.DataFrame,
    start_col: str,
    value_col: str,
    support_col: str,
    support: int = 5,
    bin_width: float = 4.0,
    x_limits: tuple[float, float] | None = None,
    city_support: int | None = None,
    smooth_window: int = 1,
    edge_mode: str = "midpoint",
) -> pd.DataFrame:
    """Connect functional shares at successive bin edges."""
    if frame.empty:
        ax.set_ylim(0, 1)
        return pd.DataFrame(columns=[start_col] + STACK_FUNCTION_ORDER)
    keep = frame.loc[
        frame["function_type"].isin(STACK_FUNCTION_ORDER)
        & frame[support_col].ge(support)
    ].copy()
    if city_support is not None and "city_unit" in keep.columns:
        city_counts = (
            keep.drop_duplicates([start_col, "city_unit"])
            .groupby(start_col)["city_unit"]
            .nunique()
        )
        supported_starts = city_counts.loc[city_counts.ge(int(city_support))].index
        keep = keep.loc[keep[start_col].isin(supported_starts)].copy()
    if keep.empty:
        ax.set_ylim(0, 1)
        return pd.DataFrame(columns=[start_col] + STACK_FUNCTION_ORDER)
    summary = keep.groupby([start_col, "function_type"], as_index=False)[
        value_col
    ].mean()
    pivot = (
        summary.pivot(index=start_col, columns="function_type", values=value_col)
        .reindex(columns=STACK_FUNCTION_ORDER)
        .fillna(0.0)
        .sort_index()
    )
    values = pivot.to_numpy(float)
    totals = values.sum(axis=1)
    valid = totals > 0
    values[valid] = values[valid] / totals[valid, None]
    starts = pivot.index.to_numpy(float)
    if valid.any():
        # Split long unsupported gaps into separate stackplot calls rather
        # than drawing an artificial diagonal bridge across an absent
        # interval.  A single missing bin is bridged for readability.
        split_points = (
            np.where(np.diff(starts) > max(bin_width * 2.2, bin_width + 1e-9))[0] + 1
        )
        runs = np.split(np.arange(len(starts)), split_points)
        for run in runs:
            run = run[valid[run]]
            if len(run) == 0:
                continue
            run_starts = starts[run]
            run_values = values[run].copy()
            if smooth_window and int(smooth_window) > 1 and len(run) > 1:
                run_values = (
                    pd.DataFrame(run_values, columns=STACK_FUNCTION_ORDER)
                    .rolling(int(smooth_window), center=True, min_periods=1)
                    .mean()
                    .to_numpy(float)
                )
                run_totals = run_values.sum(axis=1)
                run_values = np.divide(
                    run_values,
                    run_totals[:, None],
                    out=np.zeros_like(run_values),
                    where=run_totals[:, None] > 0,
                )
            if edge_mode == "start":
                # Treat each composition as the value for the interval that
                # starts at this x-position.  Adjacent bins therefore join
                # directly from x=0 (or the first supported year), with no
                # duplicated first value and no artificial 0--2.5 plateau.
                # Do not repeat the last value out to the nominal right
                # boundary: that creates an artificial horizontal tail.
                x_values = run_starts
                y_values = run_values
            else:
                centres = run_starts + bin_width / 2.0
                x_values = np.r_[run_starts[0], centres, run_starts[-1] + bin_width]
                y_values = np.vstack([run_values[0], run_values, run_values[-1]])
            ax.stackplot(
                x_values,
                y_values.T,
                colors=[FUNCTION_COLORS[f] for f in STACK_FUNCTION_ORDER],
                alpha=0.88,
                linewidth=0.35,
                edgecolor="white",
            )
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
    if x_limits is not None:
        ax.set_xlim(*x_limits)
    return pivot.reset_index()


def _draw_radial_stack(
    ax,
    frame: pd.DataFrame,
    display_extent_km: float,
    axis_max_km: float,
    tick_values: list[float],
) -> pd.DataFrame:
    """Draw D90-decile shares to a panel-specific extent on a common x-axis."""
    ax.set_ylim(0, 1)
    ax.set_xlim(0, axis_max_km)
    ax.set_xticks(tick_values)
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
    if frame.empty:
        return pd.DataFrame(
            columns=["normalized_distance_bin_start"] + STACK_FUNCTION_ORDER
        )

    keep = frame.loc[frame["city_n"].ge(1)].copy()
    if keep.empty:
        return pd.DataFrame(
            columns=["normalized_distance_bin_start"] + STACK_FUNCTION_ORDER
        )

    pivot = (
        keep.pivot(
            index="normalized_distance_bin_start",
            columns="function_type",
            values="mean_share",
        )
        .reindex(columns=STACK_FUNCTION_ORDER)
        .fillna(0.0)
        .sort_index()
    )
    values = pivot.to_numpy(float)
    totals = values.sum(axis=1)
    values = np.divide(
        values,
        totals[:, None],
        out=np.zeros_like(values),
        where=totals[:, None] > 0,
    )
    normalized_starts = pivot.index.to_numpy(float)
    display_starts = normalized_starts * display_extent_km
    bin_width_km = display_extent_km * (
        float(frame["normalized_bin_width"].iloc[0])
        if "normalized_bin_width" in frame
        else 0.1
    )
    split_points = np.where(np.diff(display_starts) > bin_width_km * 1.001)[0] + 1
    for run in np.split(np.arange(len(display_starts)), split_points):
        if len(run) == 0:
            continue
        run_starts = display_starts[run]
        run_values = values[run]
        x_values = np.r_[run_starts, run_starts[-1] + bin_width_km]
        y_values = np.vstack([run_values, run_values[-1]])
        ax.stackplot(
            x_values,
            y_values.T,
            colors=[FUNCTION_COLORS[f] for f in STACK_FUNCTION_ORDER],
            alpha=0.88,
            linewidth=0.35,
            edgecolor="white",
        )

    ax.set_ylim(0, 1)
    ax.set_xlim(0, axis_max_km)
    ax.set_xticks(tick_values)
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
    return pivot.reset_index()


def draw_d90_normalized_function_stack(ax, frame, *args, **kwargs):
    return _draw_radial_stack(ax, apply_endpoint_rule(frame), *args, **kwargs)


def plot_figure2(
    spatial_ind,
    stock,
    kde,
    calendar,
    calendar_mean,
    fcal,
    aligned,
    aligned_mean,
    fal,
    cities,
    output_stem="Figure2",
    spatial_groups=None,
    spatial_colors=None,
    text_scale=1.4,
):
    cities = cities.copy()
    spatial_groups = list(spatial_groups or SCALE_SHAPE_ORDER)
    spatial_colors = spatial_colors or SCALE_SHAPE_COLORS
    fig = plt.figure(figsize=(17.2, 11.6))
    outer = fig.add_gridspec(
        5,
        1,
        height_ratios=[1.9, 0.82, 0.32, 0.78, 0.32],
        left=0.055,
        right=0.985,
        top=0.975,
        bottom=0.095,
        hspace=0.46,
    )
    top = outer[0].subgridspec(1, 3, width_ratios=[1, 1, 2], wspace=0.18)
    normalized_all_city_shares = None
    normalized_group_shares = None
    normalized_city_shares, normalized_all_city_shares, normalized_group_shares = (
        build_d90_normalized_function_shares(stock)
    )
    normalized_city_shares.to_csv(
        TABLES / f"{output_stem}_d90_normalized_function_shares_by_city.csv",
        index=False,
    )
    normalized_all_city_shares.to_csv(
        TABLES / f"{output_stem}_d90_normalized_function_shares_all_cities.csv",
        index=False,
    )
    normalized_group_shares.to_csv(
        TABLES / f"{output_stem}_d90_normalized_function_shares_by_group.csv",
        index=False,
    )
    normalized_group_shares.to_csv(
        TABLES / "Figure2_Spatial_distance_function_shares.csv", index=False
    )
    normalized_all_city_shares.to_csv(
        TABLES / "Figure2_Spatial_all_city_distance_function_shares.csv", index=False
    )
    normalized_city_shares.to_csv(
        TABLES / "Figure2_Spatial_distance_function_shares_by_city.csv", index=False
    )
    ax_a = fig.add_subplot(top[0, 2])
    x_col, y_col = ("spatial_scale_km", "spatial_central_density_score")
    x_median = float(spatial_ind["sample_median_spatial_scale_km"].iloc[0])
    y_median = float(spatial_ind["central_density_cut"].iloc[0])
    x_label = "High-rise footprint, D90 (km)"
    y_label = "Inner / outer density score, S20"
    title = ""
    ax_a.axvline(x_median, color="#8A9096", ls="--", lw=0.75)
    ax_a.axhline(y_median, color="#8A9096", ls="--", lw=0.75)
    for continent, continent_marker in CONTINENT_MARKERS.items():
        for region in ["Global North", "Global South"]:
            g = spatial_ind.loc[
                spatial_ind["continent"].eq(continent)
                & spatial_ind["global_group"].eq(region)
            ]
            if g.empty:
                continue
            stock_size = (
                g["analysis_stock_2025"]
                .fillna(
                    g["analysis_stock_2025"].median()
                    if g["analysis_stock_2025"].notna().any()
                    else 30
                )
                .to_numpy(float)
            )
            sizes = np.clip(14.0 + np.sqrt(stock_size) * 4.0, 20.0, 180.0)
            ax_a.scatter(
                g[x_col],
                g[y_col],
                s=sizes,
                color=REGION_COLORS[region],
                marker=continent_marker,
                edgecolor="white",
                linewidth=0.5,
                alpha=0.72,
                zorder=3,
            )
    labels = (
        set(spatial_ind.nlargest(7, x_col)["city"])
        | set(spatial_ind.nlargest(7, y_col)["city"])
        | set(
            spatial_ind.loc[
                spatial_ind["representative_city"].astype(str).str.lower().eq("true"),
                "city",
            ]
        )
    )
    for _, r in spatial_ind.loc[spatial_ind["city"].isin(labels)].iterrows():
        ax_a.annotate(
            r["city_display"],
            (r[x_col], r[y_col]),
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=5.6,
            color=INK,
        )
    ax_a.set_title(title, pad=4)
    ax_a.set_xlabel(x_label, fontsize=8.0, labelpad=8)
    ax_a.set_ylabel(y_label)
    ax_a.set_xlim(-0.2, max(23, float(spatial_ind[x_col].max()) * 1.05))
    ax_a.set_ylim(-0.02, max(1.0, float(spatial_ind[y_col].max()) * 1.07))
    panel_label(ax_a, "C", x=-0.12, y=1.08)
    ax_a.legend(
        handles=encoding_legend(),
        loc="upper left",
        ncol=4,
        frameon=False,
        fontsize=7.5,
        columnspacing=0.7,
        handletextpad=0.3,
        borderaxespad=0.45,
    )
    plot_all_city_summary_panels(
        fig,
        top,
        stock,
        calendar,
        fcal,
        kde,
        panel_indices=(0, 1),
        panel_labels=("A", "B"),
    )
    kde_de = kde
    distance_de = normalized_group_shares
    calendar_de, calendar_mean_de, fcal_de = (calendar, calendar_mean, fcal)
    _aligned_de, _aligned_mean_de, _fal_de = (aligned, aligned_mean, fal)
    de_groups = spatial_groups
    de_colors = spatial_colors
    dgrid = mpl.gridspec.GridSpecFromSubplotSpec(
        2,
        len(de_groups),
        subplot_spec=outer[1:3],
        height_ratios=[0.8, 0.36],
        wspace=0.18,
        hspace=0.2,
    )
    first_density = None
    density_axes = []
    d_function_axis_max = dict(zip(SCALE_SHAPE_ORDER, [12, 15, 20, 30]))
    for j, q in enumerate(de_groups):
        ax = fig.add_subplot(dgrid[0, j], sharey=first_density)
        ax_f = fig.add_subplot(dgrid[1, j], sharex=ax)
        first_density = ax if first_density is None else first_density
        density_axes.append(ax)
        color = de_colors[q]
        g = kde_de.loc[
            kde_de["spatial_quadrant"].eq(q) & kde_de["series_type"].eq("city")
        ]
        cities_q = g["city"].dropna().unique().tolist()
        for city in cities_q:
            line = g.loc[g["city"].eq(city)]
            ax.plot(
                line["distance_km"], line["density"], color=color, alpha=0.14, lw=0.55
            )
        mean = kde_de.loc[
            kde_de["spatial_quadrant"].eq(q)
            & kde_de["series_type"].eq("equal_city_mean")
        ]
        if not mean.empty:
            ax.plot(mean["distance_km"], mean["density"], color=color, lw=2.2)
        float(kde_de["density"].quantile(0.997)) if not kde_de.empty else 1.0
        ax.set_xlim(0, 30)
        ax.set_xticks([0, 10, 20, 30])
        ax.set_ylim(0, 0.35)
        ax.set_yticks([0, 0.1, 0.2, 0.3], ["0.0", "0.1", "0.2", "0.3"])
        ax.tick_params(axis="x", labelbottom=False)
        display_q = SCALE_SHAPE_SHORT.get(q, q)
        ax.set_title(
            f"{display_q} (n={len(cities_q)})",
            color=color,
            fontweight="bold",
            fontsize=8.0,
            pad=3,
        )
        ax.set_ylabel("Density per km" if j == 0 else "")
        subset = cities.loc[cities["city"].isin(cities_q)]
        counts = (
            subset["global_group"]
            .value_counts()
            .reindex(["Global North", "Global South"], fill_value=0)
        )
        inset = ax.inset_axes([0.73, 0.43, 0.24, 0.5], zorder=10)
        inset.set_facecolor((1, 1, 1, 0.86))
        inset.pie(
            counts.values,
            radius=1,
            colors=[REGION_COLORS[k] for k in ["Global North", "Global South"]],
            startangle=90,
            counterclock=False,
            wedgeprops={"width": 0.32, "edgecolor": "white", "linewidth": 0.55},
        )
        inset.text(
            0,
            0,
            f"n={len(subset)}",
            ha="center",
            va="center",
            fontsize=5.8,
            fontweight="bold",
        )
        inset.axis("off")
        fgroup = distance_de.loc[distance_de["spatial_quadrant"].eq(q)]
        display_extent_km = d_function_axis_max[q]
        draw_d90_normalized_function_stack(
            ax_f,
            fgroup,
            display_extent_km=display_extent_km,
            axis_max_km=30,
            tick_values=[0, 10, 20, 30],
        )
        ax_f.set_xlabel("Equivalent distance (km)", fontsize=6.8, labelpad=1)
        ax_f.set_ylim(0, 1)
        ax_f.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
        ax_f.set_ylabel("Function share" if j == 0 else "")
    density_panel_label = "D"
    panel_label(density_axes[0], density_panel_label, x=-0.17, y=1.12)
    egrid = mpl.gridspec.GridSpecFromSubplotSpec(
        2,
        len(de_groups),
        subplot_spec=outer[3:5],
        height_ratios=[0.78, 0.3],
        wspace=0.18,
        hspace=0.15,
    )
    e_axes = []
    e_distance, e_distance_mean, e_function = (calendar_de, calendar_mean_de, fcal_de)
    e_x_col = "period_midpoint"
    e_xlim = (1900, END_YEAR)
    e_ticks = [1900, 1940, 1980, 2020]
    e_xlabel = "Completion year"
    for j, q in enumerate(de_groups):
        color = de_colors[q]
        ax = fig.add_subplot(egrid[0, j])
        ax_f = fig.add_subplot(egrid[1, j], sharex=ax)
        e_axes.append(ax)
        g = e_distance.loc[e_distance["spatial_quadrant"].eq(q)]
        mean = e_distance_mean.loc[e_distance_mean["spatial_quadrant"].eq(q)]
        for city, cd in g.groupby("city_unit"):
            sx, sy = smooth_xy(cd[e_x_col], cd["median_distance_km"], 0, 30)
            if len(sx):
                ax.plot(sx, sy, color=color, alpha=0.16, lw=0.58)
        mean_supported = mean.loc[mean["city_n"].ge(2)]
        sx, sy = smooth_xy(
            mean_supported[e_x_col], mean_supported["mean_median_distance_km"], 0, 30
        )
        if len(sx):
            ax.plot(sx, sy, color=color, lw=2.25)
        ax.set_xlim(*e_xlim)
        ax.set_ylim(0, 12.5)
        ax.set_yticks([0, 5, 10], ["0", "5", "10"])
        ax.set_xticks(e_ticks)
        ax.tick_params(labelbottom=False)
        display_q = SCALE_SHAPE_SHORT.get(q, q)
        ax.set_title(
            f"{display_q} (n={g['city_unit'].nunique()})",
            color=color,
            fontweight="bold",
            fontsize=8.0,
            pad=3,
        )
        ax.set_ylabel("Median distance (km)" if j == 0 else "")
        fgroup = e_function.loc[e_function["spatial_quadrant"].eq(q)]
        draw_stacked_function_share_step(
            ax_f,
            fgroup,
            start_col="period_start",
            value_col="function_share",
            support_col="known_n",
            support=5,
            bin_width=5,
            edge_mode="start",
            x_limits=e_xlim,
            city_support=3,
            smooth_window=3,
        )
        ax_f.set_xlim(*e_xlim)
        ax_f.set_ylim(0, 1)
        ax_f.set_xticks(e_ticks)
        ax_f.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
        ax_f.set_xlabel(e_xlabel)
        ax_f.set_ylabel("Function share" if j == 0 else "")
    temporal_panel_label = "E"
    panel_label(e_axes[0], temporal_panel_label, x=-0.17, y=1.12)
    function_handles = [
        Patch(
            facecolor=FUNCTION_COLORS[f],
            edgecolor="white",
            linewidth=0.35,
            label=FUNCTION_LABELS[f],
        )
        for f in STACK_FUNCTION_ORDER
    ]
    region_handles = [
        Line2D(
            [0],
            [0],
            marker=None,
            linestyle="-" if region == "Global North" else (0, (3.0, 2.0)),
            color=REGION_COLORS[region],
            markerfacecolor="white",
            markeredgecolor=REGION_COLORS[region],
            markersize=5.2,
            linewidth=1.0,
            label=f"{region} (city / mean)",
        )
        for region in ["Global North", "Global South"]
    ]
    fig.legend(
        handles=function_handles,
        frameon=False,
        ncol=4,
        loc="lower left",
        bbox_to_anchor=(0.055, 0.012),
        columnspacing=1.0,
        handlelength=1.8,
        fontsize=8.2,
    )
    fig.legend(
        handles=region_handles,
        frameon=False,
        ncol=2,
        loc="lower right",
        bbox_to_anchor=(0.985, 0.012),
        columnspacing=0.9,
        handletextpad=0.35,
        fontsize=8.2,
    )
    scale_figure_text(fig, text_scale)
    return fig


def plot_all_city_summary_panels(
    fig, top, stock, calendar, fcal, kde, panel_indices=(0, 1), panel_labels=("A", "B")
):
    """Draw radial and calendar profiles by region."""
    group_of_city = (
        stock.drop_duplicates("city_unit").set_index("city_unit").global_group
    )
    ns_stock = stock.copy()
    ns_stock["spatial_quadrant"] = ns_stock.global_group
    _, _, ns_radial = build_d90_normalized_function_shares(ns_stock)
    ns_radial.to_csv(
        TABLES / "Figure2_AB_north_south_normalized_function_shares.csv", index=False
    )
    cal = calendar.copy()
    cal["global_group"] = cal.city_unit.map(group_of_city)
    fun = fcal.copy()
    fun["global_group"] = fun.city_unit.map(group_of_city)
    city_kde = kde.loc[kde.series_type.eq("city")].copy()
    city_kde["global_group"] = city_kde.city.map(group_of_city)
    density_means = city_kde.groupby(
        ["global_group", "distance_km"], as_index=False
    ).density.mean()
    cal_means = cal.groupby(
        ["global_group", "period_start", "period_midpoint"], as_index=False
    ).agg(
        mean_median_distance_km=("median_distance_km", "mean"),
        city_n=("city_unit", "nunique"),
    )
    density_means.to_csv(
        TABLES / "Figure2_AB_north_south_density_mean.csv", index=False
    )
    cal_means.to_csv(TABLES / "Figure2_AB_north_south_calendar_mean.csv", index=False)
    for j, kind in enumerate(["radial", "calendar"]):
        grid = top[0, panel_indices[j]].subgridspec(
            2, 1, height_ratios=[0.75, 0.75], hspace=0.22
        )
        ax = fig.add_subplot(grid[0])
        bands = grid[1].subgridspec(2, 1, hspace=0.25)
        for i, region in enumerate(["Global North", "Global South"]):
            color = REGION_COLORS[region]
            ls = "-" if i == 0 else (0, (3.0, 2.0))
            if kind == "radial":
                lines = city_kde.loc[city_kde.global_group.eq(region)]
                for _, line in lines.groupby("city"):
                    ax.plot(
                        line.distance_km, line.density, color=color, alpha=0.1, lw=0.45
                    )
                mean = density_means.loc[density_means.global_group.eq(region)]
                ax.plot(mean.distance_km, mean.density, color=color, lw=2.0, ls=ls)
            else:
                for _, line in cal.loc[cal.global_group.eq(region)].groupby(
                    "city_unit"
                ):
                    ax.plot(
                        line.period_midpoint,
                        line.median_distance_km,
                        color=color,
                        alpha=0.1,
                        lw=0.45,
                    )
                mean = cal_means.loc[cal_means.global_group.eq(region)]
                supported = mean.loc[mean.city_n.ge(3)].sort_values("period_midpoint")
                sx, sy = smooth_xy(
                    supported.period_midpoint, supported.mean_median_distance_km, 0, 30
                )
                if len(sx) >= 2:
                    ax.plot(sx, sy, color=color, lw=2.0, ls=ls)
            af = fig.add_subplot(bands[i], sharex=ax)
            if kind == "radial":
                draw_d90_normalized_function_stack(
                    af,
                    ns_radial.loc[ns_radial.spatial_quadrant.eq(region)],
                    display_extent_km=20,
                    axis_max_km=30,
                    tick_values=[0, 10, 20, 30],
                )
                xlabel = "Equivalent distance (km)"
            else:
                draw_stacked_function_share_step(
                    af,
                    fun.loc[fun.global_group.eq(region)],
                    start_col="period_start",
                    value_col="function_share",
                    support_col="known_n",
                    support=2,
                    bin_width=5,
                    edge_mode="start",
                    smooth_window=3,
                    x_limits=(1900, END_YEAR),
                )
                af.set_xticks([1900, 1980, 2020])
                xlabel = "Completion year"
            af.set_ylim(0, 1)
            af.set_yticks([0, 1])
            af.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1, decimals=0))
            af.tick_params(axis="both", labelsize=6.5, length=2, pad=1.5)
            af.tick_params(axis="x", labelbottom=i == 1)
            if kind == "radial":
                af.text(
                    0.985,
                    0.48,
                    region.replace("Global ", ""),
                    transform=af.transAxes,
                    ha="right",
                    va="center",
                    fontsize=6.5,
                    fontweight="bold",
                    color=color,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=0.6),
                )
            if i == 0:
                af.set_ylabel("Function share", fontsize=7.1)
            else:
                af.set_xlabel(xlabel, fontsize=8.0, labelpad=1)
        ax.tick_params(axis="x", labelbottom=False)
        if kind == "radial":
            ax.set_xlim(0, 30)
            ax.set_ylim(0, 0.45)
            ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4], ["0.0", "0.1", "0.2", "0.3", "0.4"])
            ax.set_xticks([0, 10, 20, 30])
            ax.set_ylabel("Density per km", fontsize=7.3)
            title = "North / South · radial density (distance in km)"
        else:
            ax.set_xlim(1900, END_YEAR)
            ax.set_ylim(0, 17.5)
            ax.set_yticks([0, 5, 10, 15], ["0", "5", "10", "15"])
            ax.set_ylabel("Median distance (km)", fontsize=7.3)
            title = "North / South · calendar profile"
        ax.set_title(title, fontsize=8.2, fontweight="bold", pad=3)
        panel_label(ax, panel_labels[j], x=-0.19, y=1.12)


def adjust_scatter_labels(fig, s):
    ax = next(
        ax for ax in fig.axes if ax.get_ylabel() == "Inner / outer density score, S20"
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = ax.get_window_extent(renderer)
    point_xy = ax.transData.transform(
        s[["spatial_scale_km", "spatial_central_density_score"]].to_numpy()
    )
    legend = ax.get_legend()
    used = [legend.get_window_extent(renderer).expanded(1.08, 1.18)] if legend else []
    audit = []
    annotations = [t for t in ax.texts if hasattr(t, "xy")]
    for text in annotations:
        box = text.get_window_extent(renderer)
        w, h = box.width, box.height
        px, py = ax.transData.transform(text.xy)
        best = None
        for radius in [9, 16, 25, 38, 55, 75, 100, 135]:
            for angle in np.linspace(0, 2 * np.pi, 24, endpoint=False):
                bx = np.clip(
                    px + radius * np.cos(angle) - w / 2,
                    bounds.x0 + 3,
                    bounds.x1 - w - 3,
                )
                by = np.clip(
                    py + radius * np.sin(angle) - h / 2,
                    bounds.y0 + 3,
                    bounds.y1 - h - 3,
                )
                candidate = Bbox.from_bounds(bx - 1.5, by - 1.5, w + 3, h + 3)
                overlaps = sum(candidate.overlaps(b) for b in used)
                points = (
                    (point_xy[:, 0] >= candidate.x0 - 2)
                    & (point_xy[:, 0] <= candidate.x1 + 2)
                    & (point_xy[:, 1] >= candidate.y0 - 2)
                    & (point_xy[:, 1] <= candidate.y1 + 2)
                ).sum()
                distance = np.hypot(bx + w / 2 - px, by + h / 2 - py)
                score = overlaps * 100000 + points * 1000 + distance
                if best is None or score < best[0]:
                    best = score, bx, by, candidate, overlaps, points
            if best[0] < 1000:
                break
        _, bx, by, candidate, overlaps, points = best
        text.set_anncoords("data")
        text.set_position(ax.transData.inverted().transform([bx, by]))
        text.set_ha("left")
        text.set_va("bottom")
        text.set_color(
            CONTINENT_COLORS[
                s.set_index("city_display").loc[text.get_text(), "continent"]
            ]
        )
        used.append(candidate)
        audit.append(
            dict(
                city=text.get_text(),
                overlaps=int(overlaps),
                covering_points=int(points),
            )
        )
    return audit


def encoding_legend():
    handles = [
        Patch(facecolor=REGION_COLORS[g], edgecolor="none", label=g)
        for g in ["Global North", "Global South"]
    ]
    handles += [
        Line2D(
            [],
            [],
            marker=marker,
            color="none",
            markerfacecolor="#68727A",
            markeredgecolor="white",
            markersize=5.8,
            label="Oceania (Australia)" if continent == "Oceania" else continent,
        )
        for continent, marker in CONTINENT_MARKERS.items()
    ]
    return handles


def apply_endpoint_rule(frame):
    frame = frame.copy()
    if "spatial_quadrant" in frame:
        mask = frame.spatial_quadrant.eq(
            SCALE_SHAPE_ORDER[1]
        ) & frame.normalized_distance_bin_start.eq(0)
        if mask.any():
            assert frame.loc[mask, "classified_building_n"].eq(87).all()
            frame.loc[mask, "mean_share"] = (
                frame.loc[mask, "function_building_n"]
                / frame.loc[mask, "classified_building_n"]
            )
    return frame


if __name__ == "__main__":
    TABLES.mkdir(parents=True, exist_ok=True)
    configure_plotting()
    s = pd.read_csv(INPUT / "spatial/Figure2_S20_city_classification.csv")
    cities = pd.read_csv(INPUT / "City_analysis_master.csv")
    b = pd.read_csv(
        INPUT / "Building_analysis_master_corrected_20261012.csv", low_memory=False
    )
    groups = s.set_index("city").global_group
    b["global_group"] = b.city_unit.map(groups)
    b = b[b.city_in_main_sample.eq(True)].copy()
    b["function_type"] = b.function_type.replace({"other_unknown": "other"})
    stock = b.loc[
        b.city_unit.isin(s.city) & b.distance_valid.eq(True) & b.distance_km.notna()
    ].copy()
    stock = stock.merge(
        s[["city", "spatial_quadrant", "D90_km"]],
        left_on="city_unit",
        right_on="city",
        validate="many_to_one",
    )
    stock["relative_bin_start"] = (stock.years_since_first_highrise // 5 * 5).astype(
        int
    )
    stock["relative_midpoint"] = stock.relative_bin_start + 2.5
    stock["period_start"] = (stock.analysis_year // 5 * 5).astype(int)
    stock["period_midpoint"] = stock.period_start + 2.5
    assert len(stock) == 26002 and stock.city_unit.nunique() == 146

    def table(name):
        return pd.read_csv(INPUT / "spatial" / f"Figure2_S20_{name}.csv")

    kde, calendar, calendar_mean, fcal, aligned, aligned_mean, fal = [
        table(key)
        for key in (
            "density",
            "calendar_distance",
            "calendar_distance_mean",
            "calendar_function_shares",
            "origin_distance",
            "origin_distance_mean",
            "origin_function_shares",
        )
    ]
    CITY_CONTINENT = s.set_index("city").continent
    fig = plot_figure2(
        s,
        stock,
        kde,
        calendar,
        calendar_mean,
        fcal,
        aligned,
        aligned_mean,
        fal,
        cities,
        spatial_groups=SCALE_SHAPE_ORDER,
        spatial_colors=SCALE_SHAPE_COLORS,
        output_stem="Figure2",
        text_scale=1.4,
    )
    axes = list(fig.axes)

    def is_share(ax):
        return np.allclose(ax.get_ylim(), [0, 1])

    a = next(ax for ax in axes if "radial density" in ax.get_title())
    b = next(ax for ax in axes if "calendar profile" in ax.get_title())
    c = next(ax for ax in axes if ax.get_ylabel() == "Inner / outer density score, S20")
    d = sorted(
        [
            ax
            for ax in axes
            if ax.get_title().startswith(("I ·", "II ·", "III ·", "IV ·"))
            and np.isclose(ax.get_ylim()[1], 0.35)
        ],
        key=lambda ax: ax.get_position().x0,
    )
    e = sorted(
        [
            ax
            for ax in axes
            if ax.get_title().startswith(("I ·", "II ·", "III ·", "IV ·"))
            and np.isclose(ax.get_ylim()[1], 12.5)
        ],
        key=lambda ax: ax.get_position().x0,
    )
    assert len(d) == len(e) == 4

    def siblings(ax):
        return sorted(
            [
                q
                for q in axes
                if q is not ax and is_share(q) and q.get_shared_x_axes().joined(q, ax)
            ],
            key=lambda q: q.get_position().y0,
            reverse=True,
        )

    af, bf = siblings(a), siblings(b)
    df = [siblings(q)[0] for q in d]
    ef = [siblings(q)[0] for q in e]
    assert len(af) == len(bf) == 2
    curves = {
        ax: [(line.get_xdata().copy(), line.get_ydata().copy()) for line in ax.lines]
        for ax in axes
    }

    def set_x(ax, left, right):
        p = ax.get_position()
        ax.set_position([left, p.y0, right - left, p.height])

    column_left = 0.055
    column_gap = 0.055
    column_width = (0.985 - column_left - 3 * column_gap) / 4
    for row in [d, e]:
        for j, ax in enumerate(row):
            left = column_left + j * (column_width + column_gap)
            set_x(ax, left, left + column_width)
    for ax in [a] + af:
        set_x(ax, d[0].get_position().x0, d[0].get_position().x1)
    for ax in [b] + bf:
        set_x(ax, d[1].get_position().x0, d[1].get_position().x1)
    set_x(c, d[2].get_position().x0, d[3].get_position().x1)
    for row, strip in zip(d + e, df + ef):
        set_x(strip, row.get_position().x0, row.get_position().x1)
    for ax in [af[-1], bf[-1]]:
        p = ax.get_position()
        ax.set_position([p.x0, c.get_position().y0, p.width, p.height])

    AXIS_FONT = 12
    TICK_FONT = 10.5
    TITLE_FONT = 11.5
    for ax in axes:
        ax.xaxis.label.set_fontsize(AXIS_FONT)
        ax.yaxis.label.set_fontsize(AXIS_FONT)
        ax.yaxis.label.set_va("center")
        ax.yaxis.label.set_ha("center")
        ax.yaxis.label.set_rotation_mode("anchor")
        ax.tick_params(axis="both", which="major", labelsize=TICK_FONT, pad=3.5)
        ax.title.set_fontsize(TITLE_FONT)
        for text in ax.texts:
            if hasattr(text, "xy"):
                text.set_fontsize(9.5)
    for ax in e:
        ax.set_title("")
    a.set_title(
        "North / South · radial density", fontsize=TITLE_FONT, fontweight="bold"
    )
    b.set_title(
        "North / South · calendar profile", fontsize=TITLE_FONT, fontweight="bold"
    )
    for ax in axes:
        legend = ax.get_legend()
        if legend:
            for text in legend.get_texts():
                text.set_fontsize(10.5)
    for legend in fig.legends:
        for text in legend.get_texts():
            text.set_fontsize(12)
    for ax in axes:
        for child in ax.child_axes:
            for text in child.texts:
                text.set_fontsize(10.5)

    left_label_x = d[0].get_position().x0 - 0.036

    def ylabel(ax, x):
        if ax.get_ylabel():
            ax.yaxis.set_label_coords(
                x,
                (ax.get_position().y0 + ax.get_position().y1) / 2,
                transform=fig.transFigure,
            )

    for ax in [a, d[0], df[0], e[0], ef[0]]:
        ylabel(ax, left_label_x)
    ylabel(b, b.get_position().x0 - 0.036)
    ylabel(c, c.get_position().x0 - 0.036)
    shared_share_labels = []
    for parent, strips in [(a, af), (b, bf)]:
        for ax in strips:
            ax.set_ylabel("")
        shared_share_labels.append(
            fig.text(
                parent.get_position().x0 - 0.036,
                (strips[0].get_position().y1 + strips[-1].get_position().y0) / 2,
                "Function share",
                rotation=90,
                rotation_mode="anchor",
                va="center",
                ha="center",
                fontsize=AXIS_FONT,
            )
        )

    def align_xlabels(row, y):
        for ax in row:
            if ax.get_xlabel():
                ax.xaxis.set_label_coords(
                    (ax.get_position().x0 + ax.get_position().x1) / 2,
                    y,
                    transform=fig.transFigure,
                )

    align_xlabels([af[-1], bf[-1], c], c.get_position().y0 - 0.027)
    align_xlabels(df, min(ax.get_position().y0 for ax in df) - 0.027)
    align_xlabels(ef, min(ax.get_position().y0 for ax in ef) - 0.027)

    label_audit = adjust_scatter_labels(fig, s)
    for label, x, y in [
        ("I", 3.8, 0.74),
        ("II", 3.8, 0.16),
        ("III", 42.5, 0.65),
        ("IV", 42.5, 0.18),
    ]:
        c.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            fontsize=12.5,
            fontweight="semibold",
            color="#52616B",
            zorder=20,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.5),
        )
    letters = {
        text.get_text(): text
        for ax in axes
        for text in ax.texts
        if text.get_text() in list("ABCDE")
    }
    assert set(letters) == set("ABCDE")
    for label, text in letters.items():
        anchor = {"A": a, "B": b, "C": c, "D": d[0], "E": e[0]}[label]
        x = (
            d[0].get_position().x0 - 0.042
            if label in "ADE"
            else anchor.get_position().x0 - 0.042
        )
        y = min(0.991, anchor.get_position().y1 + 0.026)
        text.set_transform(fig.transFigure)
        text.set_position((x, y))
        text.set_text(label.lower())
        text.set_fontsize(21)
        text.set_ha("left")
        text.set_va("top")

    for ax, lines in curves.items():
        for line, (x, y) in zip(ax.lines, lines):
            np.testing.assert_array_equal(line.get_xdata(), x)
            np.testing.assert_array_equal(line.get_ydata(), y)
    for legend in fig.legends:
        box = legend.get_bbox_to_anchor().transformed(fig.transFigure.inverted())
        legend.set_bbox_to_anchor((box.x0, 0.012), transform=fig.transFigure)
    displayed = apply_endpoint_rule(build_d90_normalized_function_shares(stock)[2])
    displayed["aggregation"] = "equal_city_mean"
    mask = displayed.spatial_quadrant.eq(
        SCALE_SHAPE_ORDER[1]
    ) & displayed.normalized_distance_bin_start.eq(0)
    displayed.loc[mask, "aggregation"] = "building_weighted"
    displayed.to_csv(
        TABLES / "Figure2_displayed_radial_function_shares.csv", index=False
    )
    mixed = displayed.loc[
        mask & displayed.function_type.eq("mixed_use"), "mean_share"
    ].iloc[0]
    assert round(100 * mixed, 1) == 13.8
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    y_label_gaps = []
    for curve, strip in [(d[0], df[0]), (e[0], ef[0])]:
        upper = curve.yaxis.label.get_window_extent(renderer)
        lower_box = strip.yaxis.label.get_window_extent(renderer)
        gap = upper.y0 - lower_box.y1
        if gap < 6:
            x, y = strip.yaxis.label.get_position()
            strip.yaxis.label.set_position(
                (x, y - (6 - gap) / (fig.get_figheight() * fig.dpi))
            )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    left_texts = [ax.yaxis.label for ax in [a, d[0], df[0], e[0], ef[0]]] + [
        shared_share_labels[0]
    ]
    left_centres = [
        float((t.get_window_extent(renderer).x0 + t.get_window_extent(renderer).x1) / 2)
        for t in left_texts
    ]
    assert np.ptp(left_centres) < 0.01, left_centres
    for curve, strip in [(d[0], df[0]), (e[0], ef[0])]:
        gap = (
            curve.yaxis.label.get_window_extent(renderer).y0
            - strip.yaxis.label.get_window_extent(renderer).y1
        )
        assert gap >= 5.99, gap
        y_label_gaps.append(float(gap))
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"Figure2.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
