"""Summarize city-level associations by sampling interval, region and building use."""

from __future__ import annotations

from matplotlib.text import Text
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"

SUPFIG = F = OUT
ESTIMATES_FILE = OUT / "associations/city_level_estimates.csv"
N, S = "Global North", "Global South"
BLUE, ORANGE = "#326CA5", "#CA3F45"
FUNCTION_ORDER = ["Total", "Public", "Residential", "Mixed use"]
INDICATORS = ["GDP per capita", "Urban population", "National urbanization"]
CADENCE_LABELS = {
    "2-year": "2-year",
    "3-year": "3-year",
    "4-year": "4-year",
    "5-year": "5-year*",
}
ASSOCIATION_INDICATOR_COLORS = {
    "GDP per capita": "#7D8991",
    "Urban population": "#326CA5",
    "National urbanization": "#CA3F45",
}


plt.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 7.0,
        "axes.labelsize": 7.0,
        "axes.titlesize": 8.0,
        "xtick.labelsize": 6.0,
        "ytick.labelsize": 6.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.linewidth": 0.55,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    }
)


def truthy(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def read_regression_estimates() -> pd.DataFrame:
    data = pd.read_csv(ESTIMATES_FILE, encoding="utf-8-sig")
    data = data[
        data.data_mode.eq("Inside-gap interpolation")
        & data.phase.eq(0)
        & data.outcome_scale.eq("Stock count")
        & data.model.eq("Level without time trend")
        & data.covariance.eq("HC3")
        & data.eligible_min14y.map(truthy)
    ].copy()
    data = data[
        (
            data.frequency.isin(["2-year", "3-year", "4-year"])
            & data.series.eq("Uniform")
        )
        | (data.frequency.eq("5-year") & data.series.eq("Append 2024"))
    ].copy()
    data["positive_q05"] = data.beta.gt(0) & data.q_bh_min14y.lt(0.05)
    data["negative_q05"] = data.beta.lt(0) & data.q_bh_min14y.lt(0.05)
    data["function"] = data.function.replace({"Public": "Public"})
    return data


def summarize_regressions(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for frequency in ["2-year", "3-year", "4-year", "5-year"]:
        freq_data = data[data.frequency.eq(frequency)]
        for function in FUNCTION_ORDER:
            for indicator in INDICATORS:
                block = freq_data[
                    freq_data.function.eq(function) & freq_data.indicator.eq(indicator)
                ]
                for group, label in [
                    ("Global North", "Global North"),
                    ("Global South", "Global South"),
                    (None, "All cities"),
                ]:
                    part = (
                        block if group is None else block[block.global_group.eq(group)]
                    )
                    n = int(part.city.nunique())
                    positive = int(part.positive_q05.sum())
                    negative = int(part.negative_q05.sum())
                    rows.append(
                        {
                            "Building function": function,
                            "Development indicator": indicator,
                            "Sampling interval": CADENCE_LABELS[frequency],
                            "Region": label,
                            "Estimable city models (n)": n,
                            "Positive coefficient, BH q < 0.05 (n)": positive,
                            "Positive coefficient, BH q < 0.05 (%)": round(
                                100 * positive / n, 1
                            )
                            if n
                            else np.nan,
                            "Negative coefficient, BH q < 0.05 (n)": negative,
                            "Median R-squared": round(float(part.r_squared.median()), 3)
                            if n
                            else np.nan,
                        }
                    )
    return pd.DataFrame(rows)


def build_figure5(summary: pd.DataFrame) -> None:
    main = summary[summary["Sampling interval"].eq("2-year")].copy()
    fig, axes = plt.subplots(1, 4, figsize=(16.0, 4.8), sharey=True)
    fig.subplots_adjust(left=0.065, right=0.995, top=0.85, bottom=0.22, wspace=0.055)
    group_order = ["All cities", N, S]
    indicator_colors = ASSOCIATION_INDICATOR_COLORS
    group_labels = ["All", "North", "South"]
    centers = np.arange(len(group_order), dtype=float)
    offsets = np.array([-0.22, 0.0, 0.22])
    bar_width = 0.15
    for panel_index, function in enumerate(FUNCTION_ORDER):
        ax = axes[panel_index]
        part = main[main["Building function"].eq(function)]
        for group_index, group in enumerate(group_order):
            group_rows = part[part["Region"].eq(group)].set_index(
                "Development indicator"
            )
            heights = [
                float(
                    group_rows.loc[indicator, "Positive coefficient, BH q < 0.05 (%)"]
                )
                for indicator in INDICATORS
            ]
            ax.bar(
                centers[group_index] + offsets,
                heights,
                width=bar_width,
                color=[indicator_colors[indicator] for indicator in INDICATORS],
                edgecolor="white",
                linewidth=0.55,
                zorder=3,
                label=group,
            )
        ax.set_title(
            function,
            loc="center",
            fontsize=13.4,
            fontweight="bold",
            pad=7,
            color="#26343D",
        )
        ax.set_xlim(-0.52, len(group_order) - 0.48)
        ax.set_ylim(0, 100)
        ax.set_xticks(centers, group_labels)
        ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100"])
        for grid_y in [25, 50, 75, 100]:
            ax.axhline(grid_y, color="#DCE1E5", linewidth=0.55, zorder=0)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines["left"].set_visible(panel_index == 0)
        ax.spines["left"].set_color("#AEB7BD")
        ax.spines["bottom"].set_color("#AEB7BD")
        ax.tick_params(length=0, labelsize=10.8, pad=4)
        if panel_index == 0:
            ax.set_ylabel("Positive models (BH q < 0.05, %)", fontsize=11.2, labelpad=7)
        else:
            ax.tick_params(labelleft=False)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=indicator_colors[indicator], label=indicator)
        for indicator in INDICATORS
    ]
    fig.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(0.995, 0.035),
        ncol=3,
        frameon=False,
        fontsize=11.2,
        columnspacing=1.65,
        handlelength=1.35,
        handletextpad=0.5,
        alignment="right",
    )
    for text in fig.findobj(Text):
        text.set_fontsize(text.get_fontsize() * 1.04)
    for extension in ["pdf", "png", "svg"]:
        fig.savefig(
            OUT / f"Figure5_Biennial_city_level_associations.{extension}",
            dpi=400,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


def plot_cadence(source) -> pd.DataFrame:
    """Build the 3/4/5-year association sensitivity figure from the regional table."""
    intervals = ["3-year", "4-year", "5-year*"]
    indicators = ["GDP per capita", "Urban population", "National urbanization"]
    functions = ["Total", "Public", "Residential", "Mixed use"]
    regions = ["All cities", "Global North", "Global South"]
    pct_col = "Positive coefficient, BH q < 0.05 (%)"
    n_col = "Positive coefficient, BH q < 0.05 (n)"
    den_col = "Estimable city models (n)"
    cadence_colors = {
        "GDP per capita": {
            "3-year": "#7D8991",
            "4-year": "#939DA4",
            "5-year*": "#A9B2B8",
        },
        "Urban population": {
            "3-year": "#326CA5",
            "4-year": "#5486B3",
            "5-year*": "#78A0C2",
        },
        "National urbanization": {
            "3-year": "#CA3F45",
            "4-year": "#D35F64",
            "5-year*": "#DD8084",
        },
    }
    fig, axes = plt.subplots(4, 3, figsize=(16.0, 10.6), sharey=True)
    fig.subplots_adjust(
        left=0.10, right=0.99, top=0.92, bottom=0.11, wspace=0.14, hspace=0.14
    )
    x = np.arange(len(intervals), dtype=float) * 0.68
    width = 0.10
    indicator_spacing = 0.14
    for i, function in enumerate(functions):
        for j, region in enumerate(regions):
            ax = axes[i, j]
            block = source[
                (source["Building function"].astype(str).str.strip() == function)
                & (source["Region"].astype(str).str.strip() == region)
            ].copy()
            for k, indicator in enumerate(indicators):
                vals = []
                for cadence in intervals:
                    row = block[
                        (
                            block["Development indicator"].astype(str).str.strip()
                            == indicator
                        )
                        & (
                            block["Sampling interval"].astype(str).str.strip()
                            == cadence
                        )
                    ]
                    if row.empty:
                        raise ValueError(
                            f"Missing cadence cell: {function}, {indicator}, {cadence}, {region}"
                        )
                    vals.append(
                        (
                            float(row.iloc[0][pct_col]),
                            int(row.iloc[0][n_col]),
                            int(row.iloc[0][den_col]),
                        )
                    )
                bars = ax.bar(
                    x + (k - 1) * indicator_spacing,
                    [v[0] for v in vals],
                    width=width,
                    color=[
                        cadence_colors[indicator][interval] for interval in intervals
                    ],
                    edgecolor="white",
                    linewidth=0.45,
                    label=None,
                    zorder=3,
                )
                for bar, (pct, num, den) in zip(bars, vals):
                    ax.annotate(
                        f"{pct:.0f}%",
                        (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 2.0),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=9.4,
                        color="#27323A",
                    )
            ax.set_ylim(0, 112)
            ax.set_xlim(-0.38, 1.74)
            ax.set_xticks(x, ["3-year", "4-year", "5-year*"])
            ax.grid(axis="y", color="#D9DEE2", linewidth=0.5, alpha=0.8, zorder=0)
            ax.tick_params(axis="both", length=0, labelsize=9.0, pad=3)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines["left"].set_color("#AEB7BD")
            ax.spines["bottom"].set_color("#AEB7BD")
            if i == 0:
                ax.set_title(
                    region,
                    loc="center",
                    fontsize=11.8,
                    fontweight="bold",
                    pad=6,
                    color="#26343D",
                )
            if j == 0:
                ax.text(
                    -0.20,
                    0.5,
                    function,
                    transform=ax.transAxes,
                    rotation=90,
                    ha="center",
                    va="center",
                    fontsize=10.8,
                    fontweight="bold",
                )
                ax.set_ylabel("Positive, BH q < 0.05 (%)", fontsize=9.5, labelpad=5)
            if i == len(functions) - 1:
                ax.set_xlabel("Sampling interval", fontsize=9.5, labelpad=4)
    indicator_handles = [
        Patch(
            facecolor=cadence_colors[indicator]["3-year"],
            edgecolor="none",
            label=indicator,
        )
        for indicator in indicators
    ]
    fig.legend(
        indicator_handles,
        indicators,
        loc="lower right",
        bbox_to_anchor=(0.99, 0.025),
        ncol=3,
        frameon=False,
        fontsize=9.7,
        handlelength=1.5,
        columnspacing=1.6,
        handletextpad=0.45,
        alignment="right",
    )
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(
            SUPFIG / f"FigureS6_Associations_by_interval_and_region.{ext}",
            bbox_inches="tight",
        )
    plt.close(fig)
    return source.copy()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    estimates = read_regression_estimates()
    groups = pd.read_csv(OUT / "city_groups.csv").set_index("city").global_group
    estimates["global_group"] = estimates.city.map(groups)
    if estimates.global_group.isna().any():
        raise ValueError("Missing city group in association estimates")
    summary = summarize_regressions(estimates)
    summary.to_csv(OUT / "association_summary.csv", index=False)
    build_figure5(summary)
    plot_cadence(summary[summary["Sampling interval"].ne("2-year")].copy())
