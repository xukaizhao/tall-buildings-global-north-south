"""Map the study cities by group and tall-building stock."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "inputs"
OUT = ROOT / "results"
import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np
import pandas as pd

FIG = OUT
S1 = "FigureS1"
WIDTH = 14.2
N, S = "Global North", "Global South"
GROUP_COLORS = {N: "#326CA5", S: "#CA3F45"}


def lon_label(value, _):
    if value == 0:
        return "0°"
    if abs(value) == 180:
        return "180°"
    return f"{abs(value):g}°{'E' if value > 0 else 'W'}"


def lat_label(value, _):
    return "0°" if value == 0 else f"{abs(value):g}°{'N' if value > 0 else 'S'}"


def geography(ax, world):
    # Geographic degrees with equal x/y scale are exactly the same Plate Carrée
    # projection as the prior equidistant-cylindrical map in projected metres.
    world.plot(
        ax=ax,
        color="#EEF0F2",
        edgecolor="#C7CCD0",
        linewidth=0.35,
        aspect=None,
        zorder=1,
    )
    ax.set(xlim=(-180, 180), ylim=(-60, 85), xlabel="Longitude", ylabel="Latitude")
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_locator(FixedLocator(np.arange(-180, 181, 60)))
    ax.yaxis.set_major_locator(FixedLocator(np.arange(-60, 61, 30)))
    ax.xaxis.set_major_formatter(FuncFormatter(lon_label))
    ax.yaxis.set_major_formatter(FuncFormatter(lat_label))
    ax.tick_params(axis="both", labelsize=10, width=0.6, length=3, pad=5)
    ax.grid(color="#DCE1E5", linewidth=0.42, linestyle=(0, (3, 4)), zorder=2)
    ax.set_axisbelow(False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.6)
        spine.set_edgecolor("#9AA3AA")
    ax.xaxis.labelpad, ax.yaxis.labelpad = 7, 9


def exports(fig, stem):
    paths = []
    for ext in ("pdf", "png", "svg"):
        path = FIG / f"{stem}.{ext}"
        fig.savefig(path, dpi=300, facecolor="white")
        paths.append(path)
    plt.close(fig)
    return paths


def build_s1(points, world):
    fig, ax = plt.subplots(figsize=(WIDTH, 6.9))
    fig.subplots_adjust(left=0.069, right=0.98, bottom=0.20, top=0.975)
    geography(ax, world)
    for group in (N, S):
        rows = points[points.global_group.eq(group)].sort_values(
            "analysis_stock_2025", ascending=False
        )
        ax.scatter(
            rows.display_lon,
            rows.display_lat,
            s=rows.analysis_stock_2025 * 0.20,
            color=GROUP_COLORS[group],
            alpha=0.62,
            edgecolor="white",
            linewidth=0.35,
            zorder=3,
        )
    handles = [
        Line2D(
            [],
            [],
            linestyle="",
            marker="o",
            color=GROUP_COLORS[g],
            markeredgecolor="white",
            markersize=7,
            label=f"{g} (n={int(points.global_group.eq(g).sum())})",
        )
        for g in (N, S)
    ]
    handles += [
        Line2D(
            [],
            [],
            linestyle="",
            marker="o",
            color="#87939C",
            markeredgecolor="white",
            markersize=np.sqrt(v * 0.20),
            label=f"{v:,} buildings",
        )
        for v in (50, 250, 1000)
    ]
    legend = fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.035),
        ncol=5,
        frameon=False,
        fontsize=10.2,
        columnspacing=1.55,
        handletextpad=0.55,
    )
    fig.canvas.draw()
    assert not ax.xaxis.label.get_window_extent().overlaps(legend.get_window_extent())
    assert sum(len(c.get_offsets()) for c in ax.collections[1:]) == len(points)
    return exports(fig, S1)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    points = pd.read_csv(OUT / "city_groups.csv")
    world = gpd.read_file(INPUT / "naturalearth_lowres.shp").to_crs(4326)
    name = next(col for col in ("name", "NAME", "ADMIN") if col in world)
    build_s1(points, world.loc[world[name].ne("Antarctica")])
