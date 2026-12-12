"""Tall-building stocks per capita and per unit of GDP per capita in 2024."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "inputs"
OUT = ROOT / "results"

import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(INPUT / "City_level_2024_stock_intensity.csv")
    added = pd.read_csv(INPUT / "S5_new_population_sources_20261102.csv").to_dict(
        "records"
    )
    for rec in added:
        mask = d.city.eq(rec["city"])
        assert (
            mask.sum() == 1
            and d.loc[mask, "population_tier"].iloc[0] == "flat_source_proxy"
        )
        rec["previous_excluded_value_10k"] = float(
            d.loc[mask, "population_2024_10k"].iloc[0]
        )
        d.loc[mask, "population_2024_10k"] = rec["population"] / 10000
        d.loc[mask, "population_tier"] = "official_city_2024_recovered"
        d.loc[mask, "population_source"] = rec["source"]
        d.loc[mask, "population_boundary"] = rec["geography"]
        d.loc[mask, "population_intensity"] = d.loc[mask, "building_stock_2024"] / (
            rec["population"] / 10000
        )
    gdp = d[d.gdp_2024_usd.notna()].copy()
    pop = d[
        d.population_tier.ne("flat_source_proxy") & d.population_2024_10k.notna()
    ].copy()
    np.testing.assert_allclose(
        gdp.gdp_intensity, gdp.building_stock_2024 * 10000 / gdp.gdp_2024_usd
    )
    np.testing.assert_allclose(
        pop.population_intensity, pop.building_stock_2024 / pop.population_2024_10k
    )
    assert not gdp.empty and not pop.empty and d.city.is_unique
    obsolete_flags = [
        name for name in d.columns
        if name.startswith(("included_in_gdp_intensity_", "included_in_current_population_intensity_"))
    ]
    d.drop(columns=obsolete_flags).assign(
        included_in_gdp_intensity=d.index.isin(gdp.index),
        included_in_population_intensity=d.index.isin(pop.index),
    ).to_csv(OUT / "S5_city_level_2024_stock_intensity.csv", index=False)
    summary = []
    for indicator, frame, col in [
        ("GDP", gdp, "gdp_intensity"),
        ("Population", pop, "population_intensity"),
    ]:
        for region, g in frame.groupby("global_group"):
            summary.append(
                {
                    "indicator": indicator,
                    "group": region,
                    "cities": len(g),
                    "median": g[col].median(),
                    "q1": g[col].quantile(0.25),
                    "q3": g[col].quantile(0.75),
                }
            )
    pd.DataFrame(summary).to_csv(OUT / "S5_group_summary.csv", index=False)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.7))
    rng = np.random.default_rng(20260930)
    colors = {"Global North": "#326CA5", "Global South": "#CA3F45"}

    def area(v, ref):
        lo, hi = np.nanpercentile(ref, [5, 95])
        return 22 + 70 * np.clip(
            (np.sqrt(v) - np.sqrt(lo)) / (np.sqrt(hi) - np.sqrt(lo)), 0, 1
        )

    for (
        ax,
        frame,
        col,
        size_col,
        title,
        ylabel,
        legendtitle,
        legendvalues,
        legendlabels,
    ) in [
        (
            axes[0],
            gdp,
            "gdp_intensity",
            "gdp_2024_usd",
            "a  GDP-standardized building stock",
            "Buildings per US$10,000 GDP per capita",
            "GDP per capita",
            [10000, 50000, 100000],
            ["US$10k", "US$50k", "US$100k"],
        ),
        (
            axes[1],
            pop,
            "population_intensity",
            "population_2024_10k",
            "b  Population-standardized building stock",
            "Buildings per 10,000 residents",
            "Urban population",
            [100, 1000, 3000],
            ["1 million", "10 million", "30 million"],
        ),
    ]:
        ref = frame[size_col].to_numpy(float)
        for x, (region, color) in enumerate(colors.items()):
            q = frame[frame.global_group.eq(region)]
            ax.scatter(
                x + rng.normal(0, 0.045, len(q)),
                q[col],
                s=area(q[size_col].to_numpy(), ref),
                c=color,
                alpha=0.68,
                edgecolors="white",
                linewidths=0.45,
                zorder=3,
            )
            ax.boxplot(
                [q[col]],
                positions=[x],
                widths=0.34,
                patch_artist=True,
                showfliers=False,
                boxprops={"facecolor": "none", "edgecolor": color, "linewidth": 1.15},
                medianprops={"color": color, "linewidth": 1.7},
                whiskerprops={"color": color, "linewidth": 0.9},
                capprops={"color": color, "linewidth": 0.9},
                zorder=2,
            )
        ax.set_xticks([0, 1], ["Global North", "Global South"])
        ax.set_yscale("log")
        ax.set_xlim(-0.42, 1.42)
        ax.set_title(title, loc="left", fontsize=11, pad=12)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color="#D9DEE2", lw=0.55, alpha=0.75)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", length=0, pad=7)
        handles = [
            Line2D(
                [],
                [],
                marker="o",
                ls="",
                color="none",
                markerfacecolor="#91999F",
                markeredgecolor="white",
                markersize=np.sqrt(area(np.array([v]), ref)[0]),
                alpha=0.62,
                label=l,
            )
            for v, l in zip(legendvalues, legendlabels)
        ]
        ax.legend(
            handles=handles,
            title=legendtitle,
            frameon=False,
            loc="lower center",
            fontsize=8,
            title_fontsize=8.5,
        )
    fig.tight_layout(w_pad=2)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"FigureS5.{ext}", dpi=350, bbox_inches="tight")
    assert not any(
        "n=" in t.get_text().lower() or "n =" in t.get_text().lower()
        for t in fig.findobj(matplotlib.text.Text)
    )
    plt.close(fig)
