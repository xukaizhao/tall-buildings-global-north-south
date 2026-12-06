"""City maps and radial profiles of tall-building completions."""

from __future__ import annotations

import math
import re
from matplotlib.text import Text
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from PIL import Image
from pyproj import Geod, Transformer


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "inputs"
OUT = ROOT / "results"

FIG = SUPTAB = OUT
CITY_FILE = INPUT / "City_analysis_master.csv"
BUILDING_FILE = INPUT / "Building_analysis_master.csv"
SPATIAL_DIR = INPUT / "city_buildings"
BASEMAP_CACHE = INPUT / "figure3_basemaps"
NORTH_ORDER = [
    "New York",
    "Toronto",
    "London",
    "Tokyo",
    "Los Angeles",
    "Sydney",
    "Hong Kong",
    "Seoul",
    "Paris",
    "Singapore",
]
SOUTH_ORDER = [
    "Istanbul",
    "Kuala Lumpur",
    "Beijing",
    "Guangzhou",
    "Dubai",
    "Jakarta",
    "Shanghai",
    "São Paulo",
    "Mumbai",
    "Bangkok",
]
CITY_MAP_FILES = {
    "New York": "投影-nyc1.shp",
    "Toronto": "投影-toronto.shp",
    "London": "投影-london.shp",
    "Tokyo": "投影-tokyo.shp",
    "Chicago": "投影-ccg1.shp",
    "Sydney": "投影-sydney.shp",
    "Hong Kong": "投影-hongkong.shp",
    "Seoul": "投影-seoul.shp",
    "Los Angeles": "投影-la.shp",
    "Paris": "投影-paris.shp",
    "Singapore": "投影-singapore.shp",
    "Istanbul": "投影-istanbul.shp",
    "Kuala Lumpur": "投影-kuala lumpur.shp",
    "Beijing": "投影-beijing.shp",
    "Guangzhou": None,
    "Dubai": "投影-dubai.shp",
    "Jakarta": "投影-jarkata1.shp",
    "Shanghai": "投影-shanghai.shp",
    "São Paulo": "投影-saopaulo.shp",
    "Mumbai": "投影-mumbai.shp",
    "Bangkok": "投影-bangkok.shp",
    "Tianjin": "投影-tianjin.shp",
}
PERIOD_COLORS = {
    "Before 1960": "#9F3D32",
    "1960–1969": "#BB4D40",
    "1970–1979": "#D0644E",
    "1980–1989": "#D57742",
    "1990–1999": "#BED0DF",
    "2000–2009": "#91B4D0",
    "2010–2019": "#6797BA",
    "2020–2025": "#4379AB",
    "Year unavailable": "#7C858D",
}
REGION_COLORS = {
    "Global North": "#326CA5",
    "Global South": "#CA3F45",
    "All cities": "#687680",
}
X_MAX_KM = 40.0
HALF_EXTENT_KM = 40.0
MAP_Y_MIN_KM = -40.0
MAP_Y_MAX_KM = 36.0
CITY_VIEW_X_OFFSET_KM = {"Guangzhou": 27.0, "Mumbai": 14.0}
CITY_VIEW_Y_OFFSET_KM = {
    "New York": 6.0,
    "Hong Kong": 6.0,
    "Singapore": 6.0,
    "Mumbai": 12.0,
}
GEOD = Geod(ellps="WGS84")


mpl.rcParams.update(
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


def clean(value: object) -> str:
    return str(value).strip().strip("'\" ").strip()


def period_from_year(value: object) -> str:
    year = parse_completion_year(value)
    if not np.isfinite(year):
        return "Year unavailable"
    if year < 1960:
        return "Before 1960"
    decade = int(year // 10) * 10
    if decade >= 2020:
        return "2020–2025"
    return f"{decade}–{decade + 9}"


def parse_completion_year(value: object) -> float:
    """Parse point years and source year bands; reject sentinel values."""
    if pd.isna(value):
        return float("nan")
    text = clean(value)
    if not text or text.lower() in {"nan", "none", "-999999", "999999"}:
        return float("nan")
    years = [int(v) for v in re.findall(r"(?<!\d)(?:18|19|20)\d{2}(?!\d)", text)]
    if years:
        year = float(np.mean(years))
        return year if 1800 <= year <= 2025 else float("nan")
    try:
        year = float(text)
    except (TypeError, ValueError):
        return float("nan")
    return year if 1800 <= year <= 2025 else float("nan")


def function_from_use(value: object, city: str) -> str:
    if pd.isna(value):
        return "Other/unknown"
    text = clean(value).lower()
    if not text or text in {"nan", "none", "unknown", "other"}:
        return "Other/unknown"
    if city in {"Beijing", "Tianjin", "Guangzhou"}:
        if text.startswith("浣忓畢"):
            return "Residential"
        if text.startswith("鍏朵粬"):
            return "Other/unknown"
        if "浣忓畢" in text and any(k in text for k in ["鍏", "鍔", "鍟"]):
            return "Mixed use"
        return "Public"
    if (
        "mixed" in text
        or "multi-use" in text
        or "multi use" in text
        or "mixed-use" in text
    ):
        return "Mixed use"
    residential = "residential" in text or "apartment" in text or "condominium" in text
    nonresidential_markers = [
        "office",
        "hotel",
        "retail",
        "commercial",
        "business",
        "conference",
        "parking garage",
        "restaurant",
        "fitness",
        "education",
        "hospital",
        "courthouse",
        "communication",
        "observation",
        "government",
        "civic",
        "science",
        "prison",
        "library",
        "museum",
        "capitol",
        "industrial",
        "warehouse",
        "telecom",
        "broadcast",
    ]
    has_nonresidential = any(marker in text for marker in nonresidential_markers)
    if residential and has_nonresidential:
        return "Mixed use"
    if residential:
        return "Residential"
    return "Public"


def building_source_points(
    city: str, city_row: pd.Series, building_master: pd.DataFrame
) -> pd.DataFrame:
    """Read point locations and classifications from the same map-ready source layer."""
    if city == "Guangzhou":
        data = building_master[
            building_master.city_display.eq(city)
            & building_master.is_true_building.map(truthy)
        ].copy()
        data["lon"] = pd.to_numeric(data.lon_num, errors="coerce")
        data["lat"] = pd.to_numeric(data.lat_num, errors="coerce")
        data["year"] = pd.to_numeric(data.completion_year, errors="coerce")
        data = data[
            data.lon.notna()
            & data.lat.notna()
            & (data.year.isna() | data.year.le(2025))
        ].copy()
        data["function"] = data.function_type.map(
            {
                "residential": "Residential",
                "non_residential": "Public",
                "mixed_use": "Mixed use",
                "other_unknown": "Other/unknown",
            }
        ).fillna("Other/unknown")
    else:
        path = SPATIAL_DIR / CITY_MAP_FILES[city]
        frame = gpd.read_file(path, encoding="latin1")
        if city in {"Beijing", "Tianjin"}:
            raw_year = frame.iloc[:, 2]
        elif city == "Shanghai":
            raw_year = frame.iloc[:, 5]
        else:
            year_col = next(
                (c for c in frame.columns if c.lower().startswith("finished")), None
            )
            if year_col is None:
                raise ValueError(f"No completion-year field for {city}")
            raw_year = frame[year_col]

        status_col = next(
            (c for c in frame.columns if c.lower().startswith("status")), None
        )
        keep = pd.Series(True, index=frame.index)
        if status_col is not None:
            keep &= frame[status_col].map(clean).str.lower().eq("built")
        year_num = pd.Series(
            raw_year.map(parse_completion_year), index=frame.index, dtype=float
        )
        keep &= year_num.isna() | year_num.le(2025)
        frame = frame.loc[keep].copy()
        year_num = year_num.loc[keep]

        if city == "Tianjin":
            # Match the GIS point layer to the cleaned 328-building inventory;
            # this also removes 24 source-layer records outside the study sample.
            code_col = frame.columns[1]
            point_ids = frame[code_col].astype(str).str.extract(r"(\d{4})$")[0]
            city_rows = building_master[
                building_master.city_display.eq(city)
                & building_master.is_true_building.map(truthy)
            ].copy()
            city_rows["_id"] = (
                pd.to_numeric(city_rows.building_id_raw, errors="coerce")
                .astype("Int64")
                .astype(str)
            )
            id_to_year = (
                city_rows.drop_duplicates("_id")
                .set_index("_id")
                .completion_year.to_dict()
            )
            id_to_function = (
                city_rows.drop_duplicates("_id")
                .set_index("_id")
                .function_type.to_dict()
            )
            point_ids_norm = (
                pd.to_numeric(point_ids, errors="coerce").astype("Int64").astype(str)
            )
            keep_inventory = point_ids_norm.isin(id_to_year)
            frame = frame.loc[keep_inventory].copy()
            point_ids_norm = point_ids_norm.loc[keep_inventory]
            year_num = pd.Series(
                point_ids_norm.map(id_to_year).to_numpy(float), index=frame.index
            )
            function_codes = point_ids_norm.map(id_to_function)
            data_function = function_codes.map(
                {
                    "residential": "Residential",
                    "non_residential": "Public",
                    "mixed_use": "Mixed use",
                    "other_unknown": "Other/unknown",
                }
            ).fillna("Other/unknown")

        if city in {"Los Angeles", "Toronto"}:
            # The source NAD83 UTM geometries use the same metric grid as WGS84 UTM
            # at this map scale; treating the coordinates as WGS84 avoids missing grids.
            zone = 11 if city == "Los Angeles" else 17
            to_lonlat = Transformer.from_crs(
                f"EPSG:{32600 + zone}", "EPSG:4326", always_xy=True
            )
            lon, lat = to_lonlat.transform(
                frame.geometry.x.to_numpy(float), frame.geometry.y.to_numpy(float)
            )
        elif city == "London":
            # Invert the British National Grid using its Airy projection without a datum grid.
            to_lonlat = Transformer.from_pipeline(
                "+proj=pipeline +step +inv +proj=tmerc +lat_0=49 +lon_0=-2 +k=0.9996012717 "
                "+x_0=400000 +y_0=-100000 +ellps=airy +units=m +no_defs "
                "+step +proj=unitconvert +xy_in=rad +xy_out=deg"
            )
            lon, lat = to_lonlat.transform(
                frame.geometry.x.to_numpy(float), frame.geometry.y.to_numpy(float)
            )
        else:
            geo = frame.to_crs("EPSG:4326")
            lon, lat = geo.geometry.x.to_numpy(float), geo.geometry.y.to_numpy(float)
        data = pd.DataFrame(
            {
                "lon": np.asarray(lon, dtype=float),
                "lat": np.asarray(lat, dtype=float),
                "year": year_num.to_numpy(float),
            },
            index=frame.index,
        )

        use_col = next(
            (c for c in frame.columns if c.lower().startswith("buildingus")), None
        )
        if city in {"Beijing", "Tianjin"}:
            use_col = frame.columns[-2]
        elif city == "Guangzhou":
            use_col = next(
                (
                    c
                    for c in frame.columns
                    if "ä½¿ç" in c or c.lower().startswith("use")
                ),
                None,
            )
        if city == "Tianjin":
            data["function"] = data_function.to_numpy()
        elif city == "Shanghai":
            # The Shanghai point layer and cleaned inventory share the source building IDs.
            ids = frame["BID"].astype(str).str.strip().str.lower()
            city_rows = building_master[building_master.city_display.eq(city)].copy()
            city_rows["_id"] = (
                city_rows.building_id_raw.astype(str).str.strip().str.lower()
            )
            id_to_function = (
                city_rows.drop_duplicates("_id")
                .set_index("_id")
                .function_type.to_dict()
            )
            mapped = ids.map(id_to_function)
            data["function"] = (
                mapped.map(
                    {
                        "residential": "Residential",
                        "non_residential": "Public",
                        "mixed_use": "Mixed use",
                        "other_unknown": "Other/unknown",
                    }
                )
                .fillna("Other/unknown")
                .to_numpy()
            )
        elif use_col is not None:
            data["function"] = (
                frame[use_col].map(lambda x: function_from_use(x, city)).to_numpy()
            )
        else:
            data["function"] = "Other/unknown"

    data = data[data.lon.between(-180, 180) & data.lat.between(-90, 90)].copy()
    wgs_to_mercator = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
    px, py = wgs_to_mercator.transform(
        data.lon.to_numpy(float), data.lat.to_numpy(float)
    )
    cx, cy = wgs_to_mercator.transform(
        float(city_row.center_lon), float(city_row.center_lat)
    )
    scale = math.cos(math.radians(float(city_row.center_lat)))
    data["x_km"] = (np.asarray(px) - cx) * scale / 1000.0
    data["y_km"] = (np.asarray(py) - cy) * scale / 1000.0
    _, _, metres = GEOD.inv(
        np.full(len(data), float(city_row.center_lon)),
        np.full(len(data), float(city_row.center_lat)),
        data.lon.to_numpy(float),
        data.lat.to_numpy(float),
    )
    data["distance_km"] = np.asarray(metres) / 1000.0
    data["period"] = data.year.map(period_from_year)
    return data[
        ["lon", "lat", "x_km", "y_km", "distance_km", "period", "function"]
    ].reset_index(drop=True)


def basemap_for(city: str) -> tuple[np.ndarray, float]:
    stem = city.lower().replace(" ", "_")
    if city == "Guangzhou" and (BASEMAP_CACHE / f"{stem}.png").exists():
        path = BASEMAP_CACHE / f"{stem}.png"
        native_half_extent_km = 70.0
    else:
        path = BASEMAP_CACHE / f"{stem}_110km.png"
        native_half_extent_km = 55.0
    if not path.exists():
        raise FileNotFoundError(f"Cached basemap is missing for {city}: {path}")
    with Image.open(path) as img:
        img = img.convert("RGB")
        return np.asarray(img), native_half_extent_km


def density_curve(
    distances: np.ndarray, grid: np.ndarray, bandwidth: float = 2.5
) -> np.ndarray:
    distances = np.asarray(distances, dtype=float)
    distances = distances[np.isfinite(distances) & (distances >= 0)]
    if not len(distances):
        return np.full(grid.shape, np.nan)
    z1 = (grid[:, None] - distances[None, :]) / bandwidth
    z2 = (grid[:, None] + distances[None, :]) / bandwidth
    kernel = np.exp(-0.5 * z1**2) + np.exp(-0.5 * z2**2)
    return kernel.sum(axis=1) / (len(distances) * bandwidth * np.sqrt(2 * np.pi))


def draw_city_map(
    ax, data: pd.DataFrame, basemap: tuple[np.ndarray, float], label: str
) -> None:
    city = label.split(" · ")[0]
    x_offset = CITY_VIEW_X_OFFSET_KM.get(city, 0.0)
    y_offset = CITY_VIEW_Y_OFFSET_KM.get(city, 0.0)
    basemap_image, native_half_extent = basemap
    ax.set_facecolor("white")
    ax.imshow(
        basemap_image,
        extent=(
            -native_half_extent - x_offset,
            native_half_extent - x_offset,
            -native_half_extent - y_offset,
            native_half_extent - y_offset,
        ),
        origin="upper",
        interpolation="antialiased",
        zorder=0,
    )
    period_order = list(PERIOD_COLORS)
    for period in period_order:
        part = data[data.period.eq(period)]
        if part.empty:
            continue
        ax.scatter(
            part.x_km - x_offset,
            part.y_km - y_offset,
            s=2.4,
            color=PERIOD_COLORS[period],
            alpha=0.82,
            linewidths=0,
            rasterized=True,
            zorder=2 + period_order.index(period) / 20,
        )
    ax.scatter(
        [-x_offset],
        [-y_offset],
        marker="o",
        s=8,
        facecolor="white",
        edgecolor="black",
        linewidth=0.65,
        zorder=6,
    )
    ax.text(
        0.035,
        0.965,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.0,
        fontweight="normal",
        color="#1F2E38",
        zorder=7,
    )
    ax.set_xlim(-HALF_EXTENT_KM, HALF_EXTENT_KM)
    ax.set_ylim(MAP_Y_MIN_KM, MAP_Y_MAX_KM)
    ax.set_box_aspect((MAP_Y_MAX_KM - MAP_Y_MIN_KM) / (2 * HALF_EXTENT_KM))
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.35)
        spine.set_edgecolor("#D7DEE2")


def draw_city_density_inset(
    map_ax,
    data: pd.DataFrame,
    density_max: float,
    leftmost: bool,
    group_color: str,
    distance_label: bool = False,
) -> None:
    """Overlay a translucent, common-scale radial-density profile on the map."""
    grid = np.linspace(0, X_MAX_KM, 321)
    density = density_curve(data.distance_km.to_numpy(float), grid)
    density_ax = map_ax.inset_axes([0.0, 0.0, 1.0, 0.235], zorder=10)
    density_ax.set_facecolor((1, 1, 1, 0.0))
    density_ax.patch.set_edgecolor("none")
    density_ax.patch.set_alpha(0.0)
    density_ax.fill_between(
        grid, 0, density, color=group_color, alpha=0.24, linewidth=0
    )
    density_ax.plot(grid, density, color=group_color, linewidth=1.05)
    density_ax.set_xlim(0, X_MAX_KM)
    density_ax.set_ylim(0, density_max)
    density_ax.set_xticks([0, 20, 40])
    density_ax.set_yticks([0.0, 0.1, 0.2, 0.3])
    if leftmost:
        density_ax.tick_params(
            axis="y", labelleft=True, left=True, labelsize=7.2, length=1.4, pad=0.8
        )
    else:
        density_ax.tick_params(axis="y", labelleft=False, left=False)
    density_ax.axhline(0.3, color="#FFFFFF", alpha=0.82, linewidth=0.65, zorder=1)
    density_ax.tick_params(
        axis="x", bottom=True, labelbottom=True, labelsize=7.2, length=1.8, pad=0.8
    )
    if distance_label:
        density_ax.set_xlabel("Distance (km)", fontsize=7.5, labelpad=1.1)
    density_ax.spines[["top", "right"]].set_visible(False)
    density_ax.spines["left"].set_color("#AEB7BD")
    density_ax.spines["bottom"].set_color("#AEB7BD")
    density_ax.spines["bottom"].set_visible(True)


def build_figure3_city_maps() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    cities = pd.read_csv(CITY_FILE, encoding="utf-8-sig").set_index("city_display")
    buildings = pd.read_csv(BUILDING_FILE, encoding="utf-8-sig")
    mapped = {}
    basemaps = {}
    display_rows = []
    for city in NORTH_ORDER + SOUTH_ORDER:
        city_row = cities.loc[city]
        if not truthy(city_row.center_verified):
            raise ValueError(f"Unverified centre for {city}")
        data = building_source_points(city, city_row, buildings)
        if data.empty:
            raise ValueError(f"No mapped records for {city}")
        mapped[city] = data
        basemaps[city] = basemap_for(city)
        x_offset = CITY_VIEW_X_OFFSET_KM.get(city, 0.0)
        y_offset = CITY_VIEW_Y_OFFSET_KM.get(city, 0.0)
        shown = (data.x_km - x_offset).between(-HALF_EXTENT_KM, HALF_EXTENT_KM) & (
            data.y_km - y_offset
        ).between(MAP_Y_MIN_KM, MAP_Y_MAX_KM)
        display_rows.append(
            {
                "City": city,
                "Country or territory": str(city_row.country_region),
                "Region": str(city_row.global_group),
                "Mapped source buildings (n)": len(data),
                "Buildings in map window (n)": int(shown.sum()),
                "View centre east of municipal reference (km)": x_offset,
                "View centre north of municipal reference (km)": y_offset,
                "Map width (km)": 2 * HALF_EXTENT_KM,
                "Map height (km)": MAP_Y_MAX_KM - MAP_Y_MIN_KM,
            }
        )

    fig = plt.figure(figsize=(13.2, 11.0), facecolor="white")
    spec = fig.add_gridspec(
        7,
        5,
        height_ratios=[0.18, 2.8, 2.8, 0.23, 2.8, 2.8, 0.50],
        left=0.028,
        right=0.994,
        top=0.986,
        bottom=0.012,
        wspace=0.025,
        hspace=0.140,
    )
    for row, title, color in [
        (0, "Global North", REGION_COLORS["Global North"]),
        (3, "Global South", REGION_COLORS["Global South"]),
    ]:
        ax = fig.add_subplot(spec[row, :])
        ax.axis("off")
        ax.text(
            0.0,
            0.06,
            title,
            ha="left",
            va="bottom",
            fontsize=12.5,
            fontweight="bold",
            color=color,
            transform=ax.transAxes,
        )

    def draw_group(order: list[str], rows: list[int]) -> None:
        for i, city in enumerate(order):
            row, col = rows[i // 5], i % 5
            map_ax = fig.add_subplot(spec[row, col])
            row_data = mapped[city]
            country = str(cities.loc[city, "country_region"])
            draw_city_map(map_ax, row_data, basemaps[city], f"{city} · {country}")
            group_color = REGION_COLORS[str(cities.loc[city, "global_group"])]
            draw_city_density_inset(
                map_ax, row_data, 0.30, col == 0, group_color, distance_label=(row == 5)
            )

    draw_group(NORTH_ORDER, [1, 2])
    draw_group(SOUTH_ORDER, [4, 5])

    period_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markersize=3.2,
            markerfacecolor=color,
            markeredgewidth=0,
            label=label,
        )
        for label, color in PERIOD_COLORS.items()
        if label != "Year unavailable"
    ]
    map_handles = [
        Line2D(
            [0], [0], color=REGION_COLORS["Global North"], lw=1.2, label="North density"
        ),
        Line2D(
            [0], [0], color=REGION_COLORS["Global South"], lw=1.2, label="South density"
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markersize=2.8,
            markerfacecolor="white",
            markeredgecolor="black",
            markeredgewidth=0.65,
            label="Municipal reference",
        ),
    ]
    legend_ax = fig.add_subplot(spec[6, :])
    legend_ax.axis("off")
    all_handles = period_handles + map_handles
    legend = legend_ax.legend(
        handles=all_handles,
        loc="center right",
        bbox_to_anchor=(1.0, 0.28),
        ncol=len(all_handles),
        frameon=False,
        fontsize=8.2,
        handletextpad=0.35,
        columnspacing=0.85,
        handlelength=1.2,
        borderaxespad=0.0,
    )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = legend.get_window_extent(renderer)
    axes_bounds = legend_ax.get_window_extent(renderer)
    if bounds.x0 < axes_bounds.x0 - 3:
        raise ValueError("Figure 3 single-row legend exceeds the available width")

    for text in fig.findobj(Text):
        text.set_fontsize(text.get_fontsize() * 1.06)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(
            FIG / f"map22cities.{ext}", dpi=500, bbox_inches="tight", pad_inches=0.045
        )
    pd.DataFrame(display_rows).to_csv(
        SUPTAB / "Figure3_map_display_windows.csv", index=False, encoding="utf-8-sig"
    )
    plt.close(fig)
    print(f"Figure 3 written with {len(mapped)} city maps: {FIG / 'map22cities.pdf'}")
    for row in display_rows:
        print(
            f"{row['City']}: mapped {row['Mapped source buildings (n)']}; "
            f"visible {row['Buildings in map window (n)']}"
        )


if __name__ == "__main__":
    build_figure3_city_maps()
