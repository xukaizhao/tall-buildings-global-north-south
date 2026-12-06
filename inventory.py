from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/inventory"
RAW_NEW = ROOT / "inputs/buildings/skyscraperpage_city_records.csv"
RAW_OLD = ROOT / "inputs/buildings/curated_original_22_buildings.csv"
RAW_GUANGZHOU_CURRENT = ROOT / "inputs/buildings/guangzhou_current_inventory.xlsx"
OLD_CENTER_DIR = ROOT / "inputs/city_centers"

DATA = OUT / "data"
CENTER_OVERRIDE_FILE = ROOT / "inputs/city_centers/city_center_overrides.csv"
TABLES = OUT / "tables"
for folder in (DATA, TABLES):
    folder.mkdir(parents=True, exist_ok=True)

CUTOFF_YEAR = 2025
NEW_CITY_THRESHOLD = 30

OLD22 = [
    "Bangkok",
    "Beijing",
    "Chicago",
    "Dubai",
    "Guangzhou",
    "Hong Kong",
    "Istanbul",
    "Jakarta",
    "Kuala Lumpur",
    "London",
    "Los Angeles",
    "Mumbai",
    "New York",
    "Paris",
    "Seoul",
    "Shanghai",
    "Singapore",
    "Sydney",
    "São Paulo",
    "Tianjin",
    "Tokyo",
    "Toronto",
]

OLD_COUNTRY = {
    "Bangkok": "Thailand",
    "Beijing": "China",
    "Chicago": "United States",
    "Dubai": "United Arab Emirates",
    "Guangzhou": "China",
    "Hong Kong": "China",
    "Istanbul": "Turkey",
    "Jakarta": "Indonesia",
    "Kuala Lumpur": "Malaysia",
    "London": "United Kingdom",
    "Los Angeles": "United States",
    "Mumbai": "India",
    "New York": "United States",
    "Paris": "France",
    "Seoul": "South Korea",
    "Shanghai": "China",
    "Singapore": "Singapore",
    "Sydney": "Australia",
    "São Paulo": "Brazil",
    "Tianjin": "China",
    "Tokyo": "Japan",
    "Toronto": "Canada",
}

# IMF World Economic Outlook (April 2024) advanced-economy classification.
# Hong Kong and Macao are separate WEO economies even though the building
# source identifies them under China; they are handled in group_for_city().
ADVANCED_ECONOMIES = {
    "Australia",
    "Austria",
    "Canada",
    "Croatia",
    "Cyprus",
    "Czech Republic",
    "Denmark",
    "Estonia",
    "Finland",
    "France",
    "Germany",
    "Greece",
    "Iceland",
    "Ireland",
    "Israel",
    "Italy",
    "Japan",
    "Latvia",
    "Lithuania",
    "Luxembourg",
    "Netherlands",
    "New Zealand",
    "Norway",
    "Portugal",
    "San Marino",
    "Singapore",
    "Slovak Republic",
    "Slovenia",
    "South Korea",
    "Spain",
    "Sweden",
    "Switzerland",
    "Taiwan",
    "United Kingdom",
    "United States",
}
ADVANCED_ECONOMY_CITY_OVERRIDES = {"Hong Kong", "Macau", "Macao"}
WEO_UNCLASSIFIED_COUNTRIES = {"North Korea"}

OLD_CENTER_FILES = {
    "Bangkok": "曼谷政府.shp",
    "Beijing": "北京政府.shp",
    "Chicago": "芝加哥政府.shp",
    "Dubai": "迪拜政府.shp",
    "Guangzhou": "广州政府.shp",
    "Hong Kong": "香港政府.shp",
    "Istanbul": "伊斯坦布尔政府.shp",
    "Jakarta": "雅加达政府.shp",
    "Kuala Lumpur": "吉隆坡政府.shp",
    "London": "伦敦政府.shp",
    "Los Angeles": "洛杉矶政府.shp",
    "Mumbai": "孟买政府.shp",
    "New York": "纽约政府.shp",
    "Paris": "巴黎政府.shp",
    "Seoul": "首尔政府.shp",
    "Shanghai": "上海市政府.shp",
    "Singapore": "新加坡政府.shp",
    "Sydney": "悉尼政府.shp",
    "São Paulo": "圣保罗政府.shp",
    "Tianjin": "天津政府.shp",
    "Tokyo": "东京政府.shp",
    "Toronto": "多伦多政府.shp",
}

DISPLAY_ALIASES = {
    "Mexico": "Mexico City",
    "Panama": "Panama City",
    "Xian": "Xi'an",
    "Balneario Camboriu": "Balneário Camboriú",
}

OCCUPIED_TOKENS = {
    "residential",
    "office",
    "hotel",
    "mixed use",
    "retail",
    "parking garage",
    "restaurant",
    "government",
    "city hall",
    "hospital",
    "conference",
    "casino",
    "cinema",
    "theatre",
    "theater",
    "museum",
    "education",
    "university",
    "library",
    "warehouse",
    "factory",
    "fitness center",
    "showroom",
    "garden",
    "courthouse",
    "school",
    "laboratory",
    "medical",
    "apartment",
    "hostel",
}
NONRES_TOKENS = {
    "office",
    "hotel",
    "retail",
    "parking garage",
    "restaurant",
    "government",
    "city hall",
    "hospital",
    "conference",
    "casino",
    "cinema",
    "theatre",
    "theater",
    "museum",
    "education",
    "university",
    "library",
    "warehouse",
    "factory",
    "fitness center",
    "showroom",
    "courthouse",
    "school",
    "laboratory",
    "medical",
}
CLEAR_NONBUILDING_TOKENS = {
    "communication",
    "electrical",
    "transportation",
    "mechanical",
    "ride",
    "monument",
    "traffic control",
    "advertising",
    "lighthouse",
    "religious",
    "cemetary",
    "cemetery",
}
CLEAR_NONBUILDING_NAME = re.compile(
    r"\b(tv|television|radio|observation|transmission|telecom)\s+tower\b|"
    r"\b(chimney|smokestack|mast|antenna|pylon|roller coaster|ferris wheel|monument|spire)\b|"
    r"\b(cathedral|church|mosque|temple)\b",
    flags=re.I,
)

VERIFIED_NEW_CENTER_PATTERNS = {
    "Busan": r"^Busan City Hall$",
    "Hangzhou": r"^City Hall$",
    "Kobe": r"^Kobe City Hall$",
    "Minneapolis": r"^Minneapolis City Hall$",
    "Philadelphia": r"^Philadelphia City Hall$",
    "Qingdao": r"^New Government Building$",
    "Wuxi": r"^Wuxi City Hall$",
    "Yokohama": r"^Yokohama City Hall$",
}


def norm_text(value: object) -> str:
    if pd.isna(value):
        return ""
    ascii_text = (
        unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode()
    )
    return re.sub(r"[^a-z0-9]+", "", ascii_text.lower())


def numeric(value: object) -> float:
    return pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]


def parse_roof_m(value: object) -> float:
    if pd.isna(value):
        return np.nan
    match = re.search(r"([-+]?[0-9]*\.?[0-9]+)", str(value).replace(",", ""))
    if not match:
        return np.nan
    val = float(match.group(1))
    text = str(value).lower()
    return val * 0.3048 if "ft" in text else val


def group_for_country(country: str) -> str:
    return "Global North" if country in ADVANCED_ECONOMIES else "Global South"


def group_for_city(country: str, city: str) -> str:
    if city in ADVANCED_ECONOMY_CITY_OVERRIDES:
        return "Global North"
    return group_for_country(country)


def group_assignment_basis(country: str, city: str) -> str:
    if city in ADVANCED_ECONOMY_CITY_OVERRIDES:
        return "IMF WEO advanced economy; city-economy override for Hong Kong/Macao"
    if country in WEO_UNCLASSIFIED_COUNTRIES:
        return "Study-assigned Global South; DPRK is outside the WEO economy classification"
    if country in ADVANCED_ECONOMIES:
        return "IMF WEO advanced economy"
    return "IMF WEO emerging and developing economy"


def region_for(country: str) -> str:
    if country in {"China", "Taiwan", "Japan", "South Korea", "North Korea"}:
        return "East Asia"
    if country in {
        "Thailand",
        "Indonesia",
        "Malaysia",
        "Singapore",
        "India",
        "Pakistan",
        "Sri Lanka",
        "Philippines",
        "Vietnam",
    }:
        return "South and Southeast Asia"
    if country in {"United States", "Canada"}:
        return "North America"
    if country in {"Brazil", "Argentina", "Mexico", "Panama", "Venezuela"}:
        return "Latin America"
    if country == "Australia":
        return "Oceania"
    return "Europe and Middle East"


def classify_function(use_raw: object, old_type: object = None) -> str:
    if old_type in {"mixed_use", "residential", "non_residential"}:
        return str(old_type)
    use = "" if pd.isna(use_raw) else str(use_raw).lower().strip()
    tokens = {t.strip() for t in use.split(";") if t.strip()}
    has_res = (
        bool(tokens & {"residential", "apartment", "hostel"}) or "residential" in use
    )
    has_substantive_nonres = bool(tokens & NONRES_TOKENS)
    if "mixed use" in use or (has_res and has_substantive_nonres):
        return "mixed_use"
    if has_res:
        return "residential"
    if has_substantive_nonres:
        return "non_residential"
    return "other_unknown"


def true_building_rule(
    name: object, use_raw: object, floors: object, schema: str
) -> tuple[bool, str, bool]:
    if schema in {"categorical_china", "coarse_china"}:
        return True, "curated_original_city_building", False
    use = "" if pd.isna(use_raw) else str(use_raw).lower().strip()
    name_text = "" if pd.isna(name) else str(name).lower().strip()
    token_set = {t.strip() for t in use.split(";") if t.strip()}
    occupied = bool(token_set & OCCUPIED_TOKENS) or any(
        t in use for t in OCCUPIED_TOKENS
    )
    nonbuilding_use = bool(token_set & CLEAR_NONBUILDING_TOKENS) and not occupied
    nonbuilding_name = bool(CLEAR_NONBUILDING_NAME.search(name_text)) and not occupied
    if nonbuilding_use or nonbuilding_name:
        reason = (
            "explicit_nonbuilding_use"
            if nonbuilding_use
            else "explicit_nonbuilding_name"
        )
        return False, reason, False
    if occupied:
        ambiguous = bool(token_set & CLEAR_NONBUILDING_TOKENS) or bool(
            CLEAR_NONBUILDING_NAME.search(name_text)
        )
        return True, "occupiable_use", ambiguous
    floor_n = numeric(floors)
    if pd.notna(floor_n) and floor_n >= 20:
        return True, "20_floor_proxy", True
    return False, "insufficient_evidence_true_building", True


def haversine_km(lat1, lon1, lat2, lon2):
    lat1 = np.radians(np.asarray(lat1, dtype=float))
    lon1 = np.radians(np.asarray(lon1, dtype=float))
    lat2 = np.radians(np.asarray(lat2, dtype=float))
    lon2 = np.radians(np.asarray(lon2, dtype=float))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def prepare_new() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(RAW_NEW)
    raw.columns = [str(c).strip() for c in raw.columns]
    raw["source_row"] = np.arange(2, len(raw) + 2)
    raw["status_norm"] = raw["status"].astype(str).str.strip().str.lower()
    raw["completion_year"] = pd.to_numeric(raw["built"], errors="coerce")
    raw["floors_num"] = pd.to_numeric(raw["floors"], errors="coerce")
    raw["lat_num"] = pd.to_numeric(raw["lat"], errors="coerce")
    raw["lon_num"] = pd.to_numeric(raw["lng"], errors="coerce")
    raw["height_m"] = raw["roof"].map(parse_roof_m)
    raw["search_norm"] = raw["search city"].map(norm_text)
    raw["actual_norm"] = raw["city"].map(norm_text)
    raw["city_match_exact"] = raw["search_norm"].eq(raw["actual_norm"])
    raw["metro_manila_split"] = raw["search city"].eq("Metro Manila")
    raw["city_match_valid"] = raw["city_match_exact"] | raw["metro_manila_split"]
    raw["valid_status"] = raw["status_norm"].eq("built")
    raw["valid_year"] = raw["completion_year"].between(
        1800, CUTOFF_YEAR, inclusive="both"
    )
    raw["new_shanghai_control_excluded"] = raw["search city"].eq("Shanghai") | raw[
        "city"
    ].eq("Shanghai")
    raw["building_id_raw"] = raw["building id"].astype("Int64").astype(str)
    raw["building_uid"] = "NEW_SPP_" + raw["building_id_raw"]
    base = raw[
        raw["valid_status"]
        & raw["valid_year"]
        & raw["city_match_valid"]
        & ~raw["new_shanghai_control_excluded"]
    ].copy()
    base["exact_priority"] = (~base["city_match_exact"]).astype(int)
    base = base.sort_values(["building_uid", "exact_priority", "source_row"]).copy()
    base["duplicate_global"] = base.duplicated("building_uid", keep="first")
    dedup = base[~base["duplicate_global"]].copy()
    decisions = dedup.apply(
        lambda r: true_building_rule(r["name"], r["use"], r["floors_num"], "new_spp"),
        axis=1,
    )
    dedup[["is_true_building", "structure_rule", "structure_ambiguous"]] = pd.DataFrame(
        decisions.tolist(), index=dedup.index
    )
    dedup["function_type"] = dedup["use"].map(classify_function)
    dedup["source_cohort"] = "new"
    dedup["city_unit"] = dedup["city"].astype(str).str.strip()
    dedup["city_display"] = dedup["city_unit"].replace(DISPLAY_ALIASES)
    dedup["country_std"] = dedup["country"].astype(str).str.strip()
    dedup["global_group"] = dedup.apply(
        lambda r: group_for_city(r["country_std"], r["city_display"]), axis=1
    )
    dedup["region"] = dedup["country_std"].map(region_for)
    dedup["analysis_year"] = dedup["completion_year"].round().astype("Int64")
    dedup["height_threshold_evidence"] = np.where(
        dedup["height_m"].notna(), "roof_height", "source_query_100m"
    )
    dedup["distance_km"] = np.nan
    dedup["distance_valid"] = False

    raw["audit_stage_reason"] = np.select(
        [
            ~raw["valid_status"],
            ~raw["valid_year"],
            raw["new_shanghai_control_excluded"],
            ~raw["city_match_valid"],
        ],
        [
            "status_not_built",
            "invalid_or_post_2025_year",
            "controlled_by_original_shanghai",
            "non_exact_city_match",
        ],
        default="eligible_for_deduplication",
    )
    return dedup, raw


def prepare_old() -> pd.DataFrame:
    old = pd.read_csv(RAW_OLD)
    old = old[
        old["city"].isin(OLD22) & old["is_in_analysis_stock"].fillna(False).astype(bool)
    ].copy()
    # Use the city workbook for Guangzhou and keep one row per building.
    old = old.loc[old["city"].ne("Guangzhou")].copy()
    gz = pd.read_excel(RAW_GUANGZHOU_CURRENT, sheet_name="wgs_point_0624")
    if len(gz) != 1050 or gz["建筑唯"].nunique() != 1050:
        raise ValueError(
            "The current Guangzhou workbook must contain 1,050 unique building IDs"
        )
    if not gz["建筑状"].astype(str).str.strip().eq("已建成").all():
        raise ValueError(
            "The current Guangzhou workbook contains records not marked completed"
        )
    height_bounds = gz["现状高度"].astype(str).str.extract(r"^\[(\d+),(\d+)\)")
    year_bounds = gz["建筑年"].astype(str).str.extract(r"^(\d{4})-(\d{4})年$")
    if height_bounds.isna().any().any() or year_bounds.isna().any().any():
        raise ValueError(
            "Could not parse all Guangzhou height or completion-year intervals"
        )
    h0, h1 = height_bounds[0].astype(float), height_bounds[1].astype(float)
    y0, y1 = year_bounds[0].astype(int), year_bounds[1].astype(int)
    if not h0.ge(100).all():
        raise ValueError(
            "A Guangzhou record has a height interval that does not establish >=100 m"
        )
    year_mid = (y0 + y1) / 2
    current = pd.DataFrame(
        {
            "city": "Guangzhou",
            "city_local": "广州",
            "global_group": "Global South",
            "building_id": gz["建筑唯"].astype(str).to_numpy(),
            "building_name": gz["建筑物"].astype(str).to_numpy(),
            "source_row": np.arange(2, len(gz) + 2),
            "distance_km": np.nan,
            "completion_year": y0.to_numpy(float),
            "completion_year_is_interval_start": True,
            "completion_year_midpoint": year_mid.to_numpy(float),
            "status": "built",
            "is_completed": True,
            "floors": gz["地上层"].astype(str).to_numpy(),
            "height_m": ((h0 + h1) / 2).to_numpy(float),
            "height_bin": gz["现状高度"].astype(str).to_numpy(),
            "height_lower_m": h0.to_numpy(float),
            "height_upper_m": h1.to_numpy(float),
            "function_raw": gz["使用类"].astype(str).to_numpy(),
            "function_type": gz["使用类"]
            .map(
                {
                    "住宅": "residential",
                    "公共建筑（商业金融、通信广播、体育文化、教育科研、行政办公）": "non_residential",
                    "其他": "unknown",
                }
            )
            .fillna("unknown")
            .to_numpy(),
            "function_schema": "coarse_china",
            "source_file": "3/data/source_inputs/Guangzhou_current_inventory.xlsx",
            "meets_100m_analysis_threshold": True,
            "is_in_analysis_stock": True,
            "analysis_year": np.floor(year_mid + 0.5).astype(int).to_numpy(),
            "lat_num": pd.to_numeric(gz["lat"], errors="coerce").to_numpy(float),
            "lon_num": pd.to_numeric(gz["lng"], errors="coerce").to_numpy(float),
        }
    )
    old = pd.concat([old, current], ignore_index=True, sort=False)
    old["analysis_year"] = pd.to_numeric(old["analysis_year"], errors="coerce")
    old["completion_year"] = pd.to_numeric(old["completion_year"], errors="coerce")
    old = old[old["analysis_year"].between(1800, CUTOFF_YEAR, inclusive="both")].copy()
    old["analysis_year"] = old["analysis_year"].round().astype("Int64")
    # The curated source's building_id field contains a display name and is not
    # unique for repeated tower names. Source row is the stable record key.
    old["building_uid"] = (
        "OLD22_"
        + old["city"].map(norm_text).str.upper()
        + "_ROW_"
        + pd.to_numeric(old["source_row"], errors="coerce")
        .fillna(pd.Series(old.index, index=old.index))
        .astype(int)
        .astype(str)
    )
    old["building_id_raw"] = old["building_id"].astype(str)
    old["name"] = (
        old.get("building_name", old["building_id"])
        .fillna(old["building_id"])
        .astype(str)
    )
    old["use"] = old["function_raw"]
    old["floors_num"] = pd.to_numeric(old["floors"], errors="coerce")
    old["lat_num"] = pd.to_numeric(old.get("lat_num"), errors="coerce")
    old["lon_num"] = pd.to_numeric(old.get("lon_num"), errors="coerce")
    decisions = old.apply(
        lambda r: true_building_rule(
            r["name"], r["function_raw"], r["floors_num"], str(r["function_schema"])
        ),
        axis=1,
    )
    old[["is_true_building", "structure_rule", "structure_ambiguous"]] = pd.DataFrame(
        decisions.tolist(), index=old.index
    )
    old["function_type"] = old.apply(
        lambda r: classify_function(r["function_raw"], r["function_type"]), axis=1
    )
    old["source_cohort"] = "original22"
    old["city_unit"] = old["city"]
    old["city_display"] = old["city"]
    old["country_std"] = old["city"].map(OLD_COUNTRY)
    old["global_group"] = old.apply(
        lambda r: group_for_city(r["country_std"], r["city_display"]), axis=1
    )
    old["region"] = old["country_std"].map(region_for)
    old["height_threshold_evidence"] = np.where(
        old["height_m"].notna(), "curated_height", "curated_original_threshold"
    )
    old.loc[old["city"].eq("Guangzhou"), "height_threshold_evidence"] = (
        "current_workbook_height_interval_lower_bound_ge_100m"
    )
    old["distance_km"] = pd.to_numeric(old["distance_km"], errors="coerce")
    old["distance_valid"] = old["distance_km"].ge(0)
    old["detail url"] = ""
    old["roof"] = old.get("height_m")
    old["status_norm"] = "built"
    old["city_match_exact"] = True
    old["metro_manila_split"] = False
    return old


def build_centers(new: pd.DataFrame, old: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if CENTER_OVERRIDE_FILE.exists():
        overrides = pd.read_csv(CENTER_OVERRIDE_FILE)
        override_lookup = overrides.set_index("city")
    else:
        override_lookup = pd.DataFrame().set_index(pd.Index([], name="city"))
    for city, filename in OLD_CENTER_FILES.items():
        path = OLD_CENTER_DIR / filename
        point = gpd.read_file(path).to_crs(4326).geometry.iloc[0]
        rows.append(
            {
                "city": city,
                "center_lat": point.y,
                "center_lon": point.x,
                "center_verified": True,
                "center_method": "curated_government_point",
                "center_source": str(path),
                "center_source_url": "",
            }
        )
    for city, group in new.groupby("city_unit"):
        coords = group[["lat_num", "lon_num"]].dropna()
        coords = coords[
            coords["lat_num"].between(-90, 90) & coords["lon_num"].between(-180, 180)
        ]
        fallback_lat = coords["lat_num"].median() if len(coords) else np.nan
        fallback_lon = coords["lon_num"].median() if len(coords) else np.nan
        if city in override_lookup.index:
            override = override_lookup.loc[city]
            verified_value = str(override.get("center_verified", "")).strip().lower()
            if verified_value in {"true", "1", "yes"}:
                rows.append(
                    {
                        "city": city,
                        "center_lat": float(override["center_lat"]),
                        "center_lon": float(override["center_lon"]),
                        "center_verified": True,
                        "center_method": str(
                            override.get("center_method", "city_government_osm")
                        ),
                        "center_source": str(override.get("center_source", "")),
                        "center_source_url": str(override.get("center_source_url", "")),
                        "center_query": str(override.get("center_query", "")),
                        "fallback_building_median_lat": fallback_lat,
                        "fallback_building_median_lon": fallback_lon,
                    }
                )
                continue
        pattern = VERIFIED_NEW_CENTER_PATTERNS.get(city)
        candidate = (
            group[group["name"].astype(str).str.match(pattern, case=False, na=False)]
            if pattern
            else group.iloc[0:0]
        )
        candidate = candidate[
            candidate["lat_num"].notna() & candidate["lon_num"].notna()
        ]
        if len(candidate):
            r = candidate.sort_values("source_row").iloc[0]
            rows.append(
                {
                    "city": city,
                    "center_lat": float(r["lat_num"]),
                    "center_lon": float(r["lon_num"]),
                    "center_verified": True,
                    "center_method": "explicit_city_hall_record",
                    "center_source": str(r["name"]),
                    "center_source_url": str(r["detail url"]),
                    "fallback_building_median_lat": fallback_lat,
                    "fallback_building_median_lon": fallback_lon,
                }
            )
        else:
            rows.append(
                {
                    "city": city,
                    "center_lat": np.nan,
                    "center_lon": np.nan,
                    "center_verified": False,
                    "center_method": "unverified_building_median_display_only",
                    "center_source": "Building-coordinate median; display and sensitivity only",
                    "center_source_url": "",
                    "fallback_building_median_lat": fallback_lat,
                    "fallback_building_median_lon": fallback_lon,
                }
            )
    centers = pd.DataFrame(rows).drop_duplicates("city", keep="first")
    centers["display_lat"] = centers["center_lat"].where(
        centers["center_verified"], centers["fallback_building_median_lat"]
    )
    centers["display_lon"] = centers["center_lon"].where(
        centers["center_verified"], centers["fallback_building_median_lon"]
    )
    centers["display_source"] = np.where(
        centers["center_verified"],
        centers["center_method"],
        "building_coordinate_median",
    )
    return centers


def assemble_master(new: pd.DataFrame, old: pd.DataFrame, centers: pd.DataFrame):
    new_counts = new[new["is_true_building"]].groupby("city_unit").size()
    new_included = set(new_counts[new_counts > NEW_CITY_THRESHOLD].index)
    new["city_in_main_sample"] = new["city_unit"].isin(new_included)
    old["city_in_main_sample"] = True

    # Verified municipal centers are used for the primary distance analysis.
    center_lookup = centers.set_index("city")
    for city in new_included:
        if city not in center_lookup.index or not bool(
            center_lookup.loc[city, "center_verified"]
        ):
            continue
        mask = (
            new["city_unit"].eq(city) & new["lat_num"].notna() & new["lon_num"].notna()
        )
        c = center_lookup.loc[city]
        new.loc[mask, "distance_km"] = haversine_km(
            new.loc[mask, "lat_num"],
            new.loc[mask, "lon_num"],
            c["center_lat"],
            c["center_lon"],
        )
        new.loc[mask, "distance_valid"] = True

    # The current Guangzhou workbook provides point coordinates. Derive its
    # building-to-centre distances from the same verified government centre
    # used for the other original-22 cities.
    if "lat_num" in old and "lon_num" in old:
        for city, group in old.groupby("city_unit"):
            if city not in center_lookup.index or not bool(
                center_lookup.loc[city, "center_verified"]
            ):
                continue
            mask = (
                old["city_unit"].eq(city)
                & old["lat_num"].notna()
                & old["lon_num"].notna()
            )
            if mask.any():
                c = center_lookup.loc[city]
                old.loc[mask, "distance_km"] = haversine_km(
                    old.loc[mask, "lat_num"],
                    old.loc[mask, "lon_num"],
                    c["center_lat"],
                    c["center_lon"],
                )
                old.loc[mask, "distance_valid"] = True

    cols = [
        "building_uid",
        "building_id_raw",
        "city_unit",
        "city_display",
        "country_std",
        "global_group",
        "region",
        "source_cohort",
        "analysis_year",
        "completion_year",
        "name",
        "use",
        "function_type",
        "floors_num",
        "height_m",
        "height_threshold_evidence",
        "lat_num",
        "lon_num",
        "distance_km",
        "distance_valid",
        "is_true_building",
        "structure_rule",
        "structure_ambiguous",
        "city_match_exact",
        "metro_manila_split",
        "detail url",
        "source_file",
        "city_in_main_sample",
    ]
    for frame in (new, old):
        for col in cols:
            if col not in frame.columns:
                frame[col] = np.nan
    audit = pd.concat([old[cols], new[cols]], ignore_index=True)
    master = audit[
        audit["is_true_building"].fillna(False).astype(bool)
        & audit["city_in_main_sample"].fillna(False).astype(bool)
    ].copy()
    master = master[
        master["analysis_year"].between(1800, CUTOFF_YEAR, inclusive="both")
    ].copy()
    master["analysis_year"] = master["analysis_year"].astype(int)
    first = (
        master.groupby("city_unit")["analysis_year"].min().rename("first_highrise_year")
    )
    master = master.merge(first, on="city_unit", how="left")
    master["years_since_first_highrise"] = (
        master["analysis_year"] - master["first_highrise_year"]
    )
    master["is_first_highrise"] = master["analysis_year"].eq(
        master["first_highrise_year"]
    )
    master["known_function"] = master["function_type"].ne("other_unknown")
    master = master.sort_values(
        ["city_unit", "analysis_year", "building_uid"]
    ).reset_index(drop=True)
    return master, audit, new_included


def build_city_table(
    master: pd.DataFrame,
    audit: pd.DataFrame,
    new: pd.DataFrame,
    centers: pd.DataFrame,
    new_included: set[str],
) -> pd.DataFrame:
    # Include all candidate administrative cities in the audit, even if below threshold.
    candidates = sorted(set(OLD22) | set(new["city_unit"].dropna().astype(str)))
    records = []
    center_lookup = centers.set_index("city")
    for city in candidates:
        cohort = "original22" if city in OLD22 else "new"
        city_all = audit[audit["city_unit"].eq(city)]
        city_master = master[master["city_unit"].eq(city)]
        raw_n = len(city_all)
        true_n = int(city_all["is_true_building"].fillna(False).sum())
        include = city in OLD22 or city in new_included
        if include:
            reason = ""
        elif true_n == NEW_CITY_THRESHOLD:
            reason = "exactly_30_true_buildings_strictly_excluded"
        elif true_n < NEW_CITY_THRESHOLD:
            reason = "30_or_fewer_true_buildings_after_cleaning"
        else:
            reason = "excluded_by_city_control_rule"
        country = OLD_COUNTRY.get(city)
        if country is None and len(city_all):
            country = str(city_all["country_std"].dropna().iloc[0])
        group = group_for_city(country, city) if country else ""
        center = (
            center_lookup.loc[city]
            if city in center_lookup.index
            else pd.Series(dtype=object)
        )
        valid_dist_n = int(city_master["distance_valid"].fillna(False).sum())
        fig2 = bool(
            include
            and center.get("center_verified", False)
            and valid_dist_n > NEW_CITY_THRESHOLD
        )
        recent = (
            city_master[city_master["analysis_year"].between(2021, 2025)].shape[0] / 5
            if include
            else np.nan
        )
        records.append(
            {
                "city": city,
                "city_display": DISPLAY_ALIASES.get(city, city),
                "country_region": country,
                "global_group": group,
                "map_region": region_for(country) if country else "",
                "source_cohort": cohort,
                "post_dedup_valid_year_records": raw_n,
                "true_building_valid_year_n": true_n,
                "analysis_stock_2025": len(city_master),
                "first_highrise_year": city_master["analysis_year"].min()
                if len(city_master)
                else np.nan,
                "recent_activity_2021_2025_mean": recent,
                "include_main_sample": include,
                "main_exclusion_reason": reason,
                "center_verified": bool(center.get("center_verified", False)),
                "center_method": center.get("center_method", ""),
                "center_lat": center.get("center_lat", np.nan),
                "center_lon": center.get("center_lon", np.nan),
                "display_lat": center.get("display_lat", np.nan),
                "display_lon": center.get("display_lon", np.nan),
                "display_source": center.get("display_source", ""),
                "distance_valid_building_n": valid_dist_n,
                "include_figure1": include,
                "include_figure2": fig2,
                "include_figure3": include,
                "include_figure4": city in OLD22,
                "figure2_exclusion_reason": ""
                if fig2
                else (
                    "not_in_main_sample"
                    if not include
                    else "unverified_center_or_30_or_fewer_valid_distances"
                ),
            }
        )
    cities = pd.DataFrame(records)
    inc = cities[cities["include_main_sample"]].copy()
    start_median = float(inc["first_highrise_year"].median())
    activity_median = float(inc["recent_activity_2021_2025_mean"].median())
    cities["start_group"] = np.where(
        cities["first_highrise_year"].le(start_median), "Earlier start", "Later start"
    )
    cities["activity_group"] = np.where(
        cities["recent_activity_2021_2025_mean"].gt(activity_median),
        "Higher recent activity",
        "Lower recent activity",
    )
    cities["temporal_type"] = cities["start_group"] + " × " + cities["activity_group"]
    cities.loc[
        ~cities["include_main_sample"],
        ["start_group", "activity_group", "temporal_type"],
    ] = ""
    cities["start_year_sample_median"] = start_median
    cities["recent_activity_sample_median"] = activity_median
    return cities


def build_first_audit(audit: pd.DataFrame, master: pd.DataFrame) -> pd.DataFrame:
    rows = []
    selected = master.groupby("city_unit")["analysis_year"].min().to_dict()
    included_cities = set(master["city_unit"])
    for city in sorted(included_cities):
        g = audit[audit["city_unit"].eq(city)].copy()
        g["analysis_year"] = pd.to_numeric(g["analysis_year"], errors="coerce")
        g = (
            g[g["analysis_year"].notna()]
            .sort_values(["analysis_year", "building_uid"])
            .head(8)
        )
        for rank, (_, r) in enumerate(g.iterrows(), 1):
            rows.append(
                {
                    "city": city,
                    "candidate_rank_by_year": rank,
                    "building_uid": r["building_uid"],
                    "building_name": r["name"],
                    "completion_year": int(r["analysis_year"]),
                    "is_true_building": bool(r["is_true_building"]),
                    "structure_rule": r["structure_rule"],
                    "structure_ambiguous": bool(r["structure_ambiguous"]),
                    "selected_first_highrise": bool(
                        r["is_true_building"]
                        and int(r["analysis_year"]) == int(selected[city])
                    ),
                    "verified_first_highrise_year": int(selected[city]),
                    "source_url": r.get("detail url", ""),
                    "source_cohort": r["source_cohort"],
                }
            )
    return pd.DataFrame(rows)


def main():
    new, raw_audit = prepare_new()
    old = prepare_old()
    centers = build_centers(new, old)
    master, audit, new_included = assemble_master(new, old, centers)
    cities = build_city_table(master, audit, new, centers, new_included)
    main_cities = cities.loc[cities["include_main_sample"]].copy()
    group_audit = main_cities[
        ["city", "city_display", "country_region", "global_group"]
    ].copy()
    group_audit["assignment_basis"] = group_audit.apply(
        lambda r: group_assignment_basis(r["country_region"], r["city_display"]), axis=1
    )
    group_audit["classification_source"] = (
        "IMF World Economic Outlook, April 2024, Groups and Aggregates"
    )
    group_audit["source_url"] = (
        "https://www.imf.org/en/publications/weo/weo-database/2024/april/groups-and-aggregates"
    )
    group_audit.to_csv(
        TABLES / "north_south_group_classification_audit.csv", index=False
    )
    # Reapply city metadata so thresholds and type assignments are available in the building table.
    master = master.merge(
        cities[["city", "temporal_type", "include_figure2"]],
        left_on="city_unit",
        right_on="city",
        how="left",
    ).drop(columns="city")
    first_audit = build_first_audit(audit, master)

    master.to_csv(DATA / "building_analysis_master.csv", index=False)
    audit.to_csv(DATA / "building_cleaning_audit.csv", index=False)
    workbook_building_cols = [
        "building_uid",
        "building_id_raw",
        "city_unit",
        "city_display",
        "country_std",
        "global_group",
        "source_cohort",
        "analysis_year",
        "first_highrise_year",
        "years_since_first_highrise",
        "name",
        "use",
        "function_type",
        "floors_num",
        "height_m",
        "lat_num",
        "lon_num",
        "distance_km",
        "structure_rule",
        "structure_ambiguous",
        "detail url",
    ]
    master[workbook_building_cols].to_csv(
        DATA / "building_analysis_workbook.csv", index=False
    )
    audit[
        audit["structure_ambiguous"].fillna(False)
        | ~audit["is_true_building"].fillna(False)
    ].to_csv(DATA / "ambiguous_and_excluded_building_audit.csv", index=False)
    raw_audit.to_csv(DATA / "new_csv_row_level_screening_audit.csv", index=False)
    cities.to_csv(DATA / "city_analysis_master.csv", index=False)
    centers.to_csv(DATA / "city_centers.csv", index=False)
    first_audit.to_csv(TABLES / "first_highrise_verification_audit.csv", index=False)


if __name__ == "__main__":
    main()
