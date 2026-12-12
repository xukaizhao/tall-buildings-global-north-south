"""Estimate D90 and relative inner density using a reflected Gaussian kernel."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from inventory import haversine_km

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "inputs"
OUT = ROOT / "results"

SPATIAL = OUT / "spatial"
FUNCTION_ORDER = ["non_residential", "residential", "mixed_use", "other"]
SCALE_SHAPE_ORDER = [
    "Small footprint × inner-dominant",
    "Small footprint × outer-dominant",
    "Large footprint × inner-dominant",
    "Large footprint × outer-dominant",
]

h = 2.5  # Bandwidth in kilometres.


def density(v, x):
    return (
        np.exp(-0.5 * ((x[:, None] - v[None, :]) / h) ** 2)
        + np.exp(-0.5 * ((x[:, None] + v[None, :]) / h) ** 2)
    ).mean(axis=1) / (h * np.sqrt(2 * np.pi))


def cdf(v, t):
    return float(np.clip(np.mean(ndtr((t - v) / h) + ndtr((t + v) / h) - 1), 0, 1))


def radial_metrics(values):
    radius = float(np.quantile(values, 0.9))
    if radius <= 0:
        raise ValueError("D90 must be positive to calculate S20.")
    inner_edge = 0.2 * radius
    inner_mass = cdf(values, inner_edge)
    inner = inner_mass / inner_edge
    outer = (cdf(values, radius) - inner_mass) / (radius - inner_edge)
    return radius, inner / (inner + outer)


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


def load_spatial_buildings():
    """Use validated distances and apply any municipal reference-point updates."""
    buildings = pd.read_csv(
        INPUT / "Building_analysis_master_corrected_20261012.csv", low_memory=False
    )
    buildings = buildings.loc[buildings.city_in_main_sample.eq(True)].copy()
    updates_path = INPUT / "spatial_reference_points.csv"
    if updates_path.is_file():
        updates = pd.read_csv(updates_path).set_index("city", verify_integrity=True)
        if not set(updates.index).issubset(buildings.city_unit):
            raise ValueError("Reference-point updates must identify cities in the inventory.")
        valid_centers = updates.latitude.between(-90, 90) & updates.longitude.between(-180, 180)
        if not valid_centers.all():
            raise ValueError("Reference-point updates must provide valid latitude and longitude.")
        changed = buildings.city_unit.isin(updates.index)
        lat = buildings.loc[changed, "lat_num"]
        lon = buildings.loc[changed, "lon_num"]
        valid = lat.between(-90, 90) & lon.between(-180, 180)
        centers = updates.reindex(buildings.loc[changed, "city_unit"])
        buildings.loc[changed, "distance_km"] = haversine_km(
            centers.latitude, centers.longitude, lat.where(valid), lon.where(valid)
        )
        buildings.loc[changed, "distance_valid"] = valid

    valid_distances = (
        buildings.distance_valid.eq(True)
        & buildings.distance_km.ge(0)
        & np.isfinite(buildings.distance_km)
    )
    buildings = buildings.loc[valid_distances].drop(columns="global_group", errors="ignore")
    buildings["function_type"] = buildings.function_type.replace({"other_unknown": "other"})
    return buildings


def classify_cities(buildings, cities):
    metrics = []
    for city, group in buildings.groupby("city_unit"):
        distances = group.distance_km.to_numpy()
        radius, score = radial_metrics(distances)
        metrics.append((city, len(distances), radius, score))
    spatial = pd.DataFrame(
        metrics, columns=["city", "valid_distance_n", "D90_km", "inner_outer_mean_score_20"]
    ).merge(cities, on="city", how="left", validate="one_to_one")
    if spatial[["global_group", "continent", "city_display", "analysis_stock_2025"]].isna().any().any():
        raise ValueError("Every spatial city requires group, location and stock metadata.")

    cutoff = spatial.D90_km.median()
    inner = spatial.inner_outer_mean_score_20
    footprint_class = np.where(spatial.D90_km.le(cutoff), 1, 3)
    spatial["class_id"] = footprint_class + inner.lt(0.5).astype(int)
    spatial["spatial_quadrant"] = spatial.class_id.map(dict(enumerate(SCALE_SHAPE_ORDER, 1)))
    spatial["spatial_scale_km"] = spatial.D90_km
    spatial["spatial_central_density_score"] = inner
    spatial["sample_median_spatial_scale_km"] = cutoff
    spatial["central_density_cut"] = 0.5
    spatial["representative_city"] = False
    for _, group in spatial.groupby("class_id"):
        coordinates = group[["D90_km", "spatial_central_density_score"]]
        scale = coordinates.std(ddof=0).replace(0, 1)
        nearest = (((coordinates - coordinates.median()) / scale) ** 2).sum(axis=1).idxmin()
        spatial.loc[nearest, "representative_city"] = True
    return spatial


def write_table(name, frame):
    frame.to_csv(SPATIAL / f"Figure2_S20_{name}.csv", index=False)


def write_density(buildings, spatial):
    grid = np.arange(801) * 0.05
    curves = pd.concat(
        [
            pd.DataFrame(
                {
                    "city": city,
                    "distance_km": grid,
                    "density": density(group.distance_km.to_numpy(), grid),
                }
            )
            for city, group in buildings.groupby("city_unit")
        ],
        ignore_index=True,
    ).merge(spatial[["city", "spatial_quadrant", "global_group"]], on="city", validate="many_to_one")
    means = curves.groupby(["spatial_quadrant", "distance_km"], as_index=False).density.mean()
    write_table(
        "density",
        pd.concat(
            [
                curves.assign(series_type="city"),
                means.assign(city="Equal-city mean", series_type="equal_city_mean"),
            ],
            ignore_index=True,
        ),
    )


def write_time_tables(buildings, spatial):
    classes = spatial.set_index("city").spatial_quadrant
    stock = buildings.assign(spatial_quadrant=buildings.city_unit.map(classes))
    for tag, source, start, midpoint, lower, upper in (
        ("calendar", "analysis_year", "period_start", "period_midpoint", 1900, 2020),
        ("origin", "years_since_first_highrise", "relative_bin_start", "relative_midpoint", 0, 60),
    ):
        bins = stock[source].astype(int) // 5 * 5
        subset = stock.assign(**{start: bins, midpoint: bins + 2.5}).loc[bins.between(lower, upper)]
        keys = ["spatial_quadrant", start, midpoint]
        distances = subset.groupby([*keys, "city_unit"], as_index=False).agg(
            median_distance_km=("distance_km", "median"), building_n=("distance_km", "size")
        )
        write_table(f"{tag}_distance", distances)
        write_table(
            f"{tag}_distance_mean",
            distances.groupby(keys, as_index=False).agg(
                mean_median_distance_km=("median_distance_km", "mean"), city_n=("city_unit", "nunique")
            ),
        )
        write_table(f"{tag}_function_shares", complete_function_shares(subset, [*keys, "city_unit"]))


if __name__ == "__main__":
    cities = pd.read_csv(OUT / "city_groups.csv")
    fields = ["city", "continent", "global_group", "city_display", "analysis_stock_2025"]
    cities = cities[fields]
    buildings = load_spatial_buildings()
    if buildings.empty:
        raise ValueError("No valid building distances were found.")
    spatial = classify_cities(buildings, cities)
    SPATIAL.mkdir(parents=True, exist_ok=True)
    write_table("city_classification", spatial)
    write_density(buildings, spatial)
    write_time_tables(buildings, spatial)
    spatial[["city", "D90_km", "inner_outer_mean_score_20", "class_id"]].rename(
        columns={"inner_outer_mean_score_20": "S20"}
    ).to_csv(OUT / "radial_metrics.csv", index=False)
