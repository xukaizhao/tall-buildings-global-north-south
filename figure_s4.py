"""Equal-city shares of tall-building uses by region and continent."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "inputs"
OUT = ROOT / "results"

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

FUN = ["residential", "non_residential", "mixed_use", "other"]
LABEL = dict(zip(FUN, ["Residential", "Public", "Mixed use", "Other / unknown"]))
CONT = ["Asia", "North America", "South America", "Europe", "Oceania", "Africa"]


def city_shares(frame):
    counts = pd.crosstab(frame.city_unit, frame.function_type).reindex(
        columns=FUN, fill_value=0
    )
    shares = counts.div(counts.sum(axis=1), axis=0)
    shares["building_n"] = counts.sum(axis=1)
    return shares.join(
        meta[["city_display", "continent", "country_std", "global_group"]]
    ).reset_index()


def stock_summary(frame, scope):
    rows = []
    city = city_shares(frame)
    dimensions = [("all", "All cities", frame)]
    dimensions += [
        ("global_group", name, frame.loc[frame.global_group.eq(name)])
        for name in ["Global North", "Global South"]
    ]
    dimensions += [
        ("continent", name, frame.loc[frame.continent.eq(name)]) for name in CONT
    ]
    dimensions += [
        (
            "continent_group",
            continent + " | " + group,
            frame.loc[frame.continent.eq(continent) & frame.global_group.eq(group)],
        )
        for continent in CONT
        for group in ["Global North", "Global South"]
    ]
    for dim, name, sub in dimensions:
        if sub.empty:
            continue
        s = city.loc[city.city_unit.isin(sub.city_unit.unique())]
        for fn in FUN:
            for weight, share in [
                ("equal_city", float(s[fn].mean())),
                ("pooled_buildings", float(sub.function_type.eq(fn).mean())),
            ]:
                rows.append(
                    dict(
                        scope=scope,
                        dimension=dim,
                        group=name,
                        weighting=weight,
                        function_type=fn,
                        function_label=LABEL[fn],
                        share=share,
                        city_n=len(s),
                        building_n=len(sub),
                        function_building_n=int(sub.function_type.eq(fn).sum()),
                    )
                )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    c = pd.read_csv(OUT / "city_groups.csv")
    b = pd.read_csv(INPUT / "Building_analysis_master.csv", low_memory=False)
    b = b.loc[b.city_in_main_sample.eq(True)].copy()
    meta = c.set_index("city")
    for col in ["global_group", "continent", "country_std", "city_display"]:
        b[col] = b.city_unit.map(meta[col])
    b["function_type"] = b.function_type.replace({"other_unknown": "other"}).fillna(
        "other"
    )
    assert set(b.city_unit) == set(meta.index)
    assert b.building_uid.is_unique
    assert b.is_true_building.eq(True).all() and b.analysis_year.le(2025).all()
    assert b[["global_group", "continent"]].notna().all().all()
    assert set(b.function_type).issubset(FUN)
    actual = b.groupby("city_unit").size().sort_index()
    expected = meta.analysis_stock_2025.reindex(actual.index).astype(int)
    np.testing.assert_array_equal(actual, expected)

    data = stock_summary(b, "main_sample")
    data = data.loc[
        data.scope.eq("main_sample")
        & data.weighting.eq("equal_city")
        & data.dimension.isin(["all", "global_group", "continent"])
    ].copy()
    data.to_csv(OUT / "FigureS4_shares.csv", index=False, encoding="utf-8-sig")
    order = [
        "All cities",
        "Global North",
        "Global South",
        "Asia",
        "North America",
        "South America",
        "Europe",
        "Oceania",
        "Africa",
    ]
    fun = ["residential", "non_residential", "mixed_use", "other"]
    colors = ["#4B82B5", "#D9655B", "#F0CD63", "#A5AFB5"]
    labels = ["Residential", "Public", "Mixed use", "Other / unknown"]
    shares = data.pivot(index="group", columns="function_type", values="share").reindex(
        order
    )[fun]
    np.testing.assert_allclose(shares.sum(axis=1), 1, atol=1e-12)
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#87949D",
            "axes.linewidth": 0.7,
            "text.color": "#263640",
            "axes.labelcolor": "#263640",
            "xtick.color": "#46545E",
            "ytick.color": "#46545E",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig, ax = plt.subplots(figsize=(7.7, 7.1))
    fig.subplots_adjust(left=0.365, right=0.96, top=0.975, bottom=0.155)
    y = np.array([0, 1, 2, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5])
    left = np.zeros(9)
    for fn, color in zip(fun, colors):
        values = shares[fn].to_numpy()
        ax.barh(
            y, values, left=left, height=0.66, color=color, edgecolor="white", lw=0.7
        )
        for yy, x, v in zip(y, left, values):
            if v >= 0.075:
                ax.text(
                    x + v / 2,
                    yy,
                    f"{100 * v:.1f}",
                    ha="center",
                    va="center",
                    fontsize=12.5,
                    color="white" if fn == "residential" else "#263640",
                )
        left += values
    row_labels = []
    for name in order:
        n = int(data.loc[data.group.eq(name), "city_n"].iloc[0])
        members = c.loc[c.continent.eq(name), "city_display"]
        label = f"{name} ({members.iloc[0]})" if len(members) == 1 else name
        row_labels.append(f"{label}  (n = {n})")
    ax.set_yticks(y, row_labels, fontsize=12.5)
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0, pad=7)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Share of buildings", labelpad=8, fontsize=13)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E7EDF1", lw=0.7)
    ax.axhline(2.75, color="#D8E1E6", lw=0.8)
    legend = fig.legend(
        handles=[
            Patch(facecolor=color, label=label) for color, label in zip(colors, labels)
        ],
        loc="lower right",
        bbox_to_anchor=(0.985, 0.025),
        frameon=False,
        ncol=4,
        fontsize=11.2,
        handlelength=1.1,
        handletextpad=0.35,
        columnspacing=0.85,
    )
    for ext in ["pdf", "png", "svg"]:
        fig.savefig(OUT / f"FigureS4.{ext}", dpi=300, facecolor="white")
    plt.close(fig)
