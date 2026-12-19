"""Run the study's core methods on fictional, small demonstration datasets."""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

from associations import bh, fit_ols
from fit_curves import anchored_model_pred, fit_relaxed
from radial_density import density, radial_metrics

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "results" / "demo"


def plot_demo(distances, panel, spatial, models, fits):
    """Visualize the computed results for the fictional cities."""
    colors = {"Demo A": "#3973A4", "Demo B": "#D16B36", "Demo C": "#329183"}
    model_labels = {"exponential": "Exponential", "logistic": "Logistic", "double_logistic": "Double logistic"}
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.15), layout="constrained")

    for row in spatial.itertuples():
        city, color = row.city, colors[row.city]
        values = distances.loc[distances.city.eq(city), "distance_km"].to_numpy()
        grid = np.linspace(0, distances.distance_km.max() + 5, 200)
        axes[0].plot(grid, density(values, grid), color=color, lw=2, label=f"{city} (D90={row.D90_km:.2f} km)")
        axes[0].axvline(row.D90_km, color=color, lw=1, ls=":", alpha=0.8)

    axes[0].set(xlabel="Distance to reference point (km)", ylabel="Density per km")
    axes[0].set_title("a  Spatial density", loc="left", fontweight="bold", fontsize=11)
    axes[0].legend(frameon=True, framealpha=0.94, edgecolor="none", fontsize=7.5)

    for city, records in panel.groupby("city", sort=True):
        records = records.sort_values("year")
        color, best = colors[city], fits[city]
        grid = np.linspace(0, 1, 200)
        gdp = np.exp(best["xmin"] + grid * (best["xmax"] - best["xmin"]))
        predicted = anchored_model_pred(best["model"], grid, best["params"], records.stock_total.iloc[0])
        axes[1].scatter(records.gdp_per_capita_usd / 1000, records.stock_total, color=color, s=16, alpha=0.8)
        axes[1].plot(gdp / 1000, predicted, color=color, lw=2, label=f"{city}: {model_labels[best['model']]}")

    axes[1].set_xscale("log")
    axes[1].set_xticks([3, 5, 10, 20, 50, 75], labels=["3", "5", "10", "20", "50", "75"])
    axes[1].set(xlabel="GDP per capita (US$ thousands, log scale)", ylabel="Cumulative stock (buildings)")
    axes[1].set_title("b  Selected growth curves", loc="left", fontweight="bold", fontsize=11)
    axes[1].legend(frameon=False, fontsize=7.5)

    for y, row in enumerate(models.itertuples()):
        error = stats.t.ppf(0.975, row.ols_df) * row.ols_hc3_se
        axes[2].errorbar(row.ols_beta, y, xerr=error, fmt="o", color=colors[row.city], lw=1.8, capsize=3, markersize=6)

    axes[2].axvline(0, color="#858585", ls="--", lw=1)
    axes[2].set_yticks(range(len(models)), models.city)
    axes[2].set_ylim(len(models) - 0.5, -0.5)
    axes[2].set(xlabel="OLS slope (95% CI)")
    axes[2].set_title("c  Stock–GDP associations", loc="left", fontweight="bold", fontsize=11)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8.5)

    fig.suptitle("Tall-building analysis workflow on simulated data", fontsize=14, fontweight="bold")
    fig.savefig(OUTPUT / "demo_summary.png", dpi=180, facecolor="white")
    plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    distances = pd.read_csv(ROOT / "demo_distances.csv")
    panel = pd.read_csv(ROOT / "demo_city_year.csv")

    spatial_rows = []
    for city, records in distances.groupby("city", sort=True):
        d90, s20 = radial_metrics(records["distance_km"].to_numpy())
        spatial_rows.append({"city": city, "n_buildings": len(records), "D90_km": d90, "S20": s20})
    spatial = pd.DataFrame(spatial_rows)
    spatial.to_csv(OUTPUT / "spatial_metrics.csv", index=False)

    model_rows = []
    fits = {}
    for city, records in panel.groupby("city", sort=True):
        records = records.sort_values("year")
        best, _ = fit_relaxed(records, "total", "gdp")
        trend = fit_ols(np.log(records["gdp_per_capita_usd"]), records["stock_total"])
        if best is None or trend is None:
            raise RuntimeError(f"Demo model could not be estimated for {city}.")
        fits[city] = best
        model_rows.append({
            "city": city,
            "n_years": len(records),
            "selected_curve": best["model"],
            "curve_bic": best["bic"],
            "curve_r_squared": best["r2"],
            "ols_beta": trend["beta"],
            "ols_hc3_se": trend["beta_se"],
            "ols_p": trend["beta_p"],
            "ols_df": trend["df_resid"],
        })
    models = pd.DataFrame(model_rows)
    models["ols_bh_q"] = bh(models["ols_p"])
    models.to_csv(OUTPUT / "city_models.csv", index=False)
    plot_demo(distances, panel, spatial, models, fits)

    print("Spatial metrics (synthetic buildings):")
    print(spatial.round(3).to_string(index=False))
    print("\nSocioeconomic models (synthetic city-year observations):")
    print(models[["city", "selected_curve", "ols_beta", "ols_bh_q"]].to_string(index=False))
    print("\nResults saved to results/demo/.")


if __name__ == "__main__":
    main()
