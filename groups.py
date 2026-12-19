"""Classify cities using NORRAG (2023) and the IMF April 2026 advanced economies."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "inputs"
OUT = ROOT / "results"

import numpy as np
import pandas as pd

from input_paths import input_csv

N, S = "Global North", "Global South"

NORRAG_NORTH = {
    "Australia",
    "Austria",
    "Belgium",
    "Canada",
    "Denmark",
    "Estonia",
    "Finland",
    "France",
    "Germany",
    "Greece",
    "Hungary",
    "Iceland",
    "Ireland",
    "Israel",
    "Italy",
    "Japan",
    "Latvia",
    "Liechtenstein",
    "Lithuania",
    "Luxembourg",
    "Monaco",
    "Netherlands",
    "New Zealand",
    "Norway",
    "Poland",
    "Portugal",
    "San Marino",
    "Slovenia",
    "Spain",
    "Sweden",
    "Switzerland",
    "United Kingdom",
    "United States",
    "South Korea",
}
IMF_ADVANCED_2026 = {
    "Australia",
    "Austria",
    "Belgium",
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
    "South Korea",
    "Latvia",
    "Liechtenstein",
    "Lithuania",
    "Luxembourg",
    "Netherlands",
    "New Zealand",
    "Norway",
    "Portugal",
    "San Marino",
    "Singapore",
    "Slovakia",
    "Slovenia",
    "Spain",
    "Sweden",
    "Switzerland",
    "Taiwan",
    "United Kingdom",
    "United States",
}
IMF_ADVANCED_SPECIAL_CITIES = {"Hong Kong", "Macau"}


def build_norrag_imf_crosswalk(source: pd.DataFrame) -> pd.DataFrame:
    audit = source.copy()
    if "city_display" in audit:
        audit.loc[audit.city.eq("Cixi"), "city_display"] = "Cixi"
    audit["norrag_global_north"] = audit["country_std"].isin(NORRAG_NORTH)
    audit["imf_weo_april_2026_advanced"] = audit["country_std"].isin(
        IMF_ADVANCED_2026
    ) | audit["city"].isin(IMF_ADVANCED_SPECIAL_CITIES)
    is_north = audit["norrag_global_north"] | audit["imf_weo_april_2026_advanced"]
    audit["global_group"] = np.where(is_north, N, S)
    audit["global_group_NORRAG_IMF"] = audit["global_group"]
    audit["policy_source"] = (
        "NORRAG List of Global South and Global North Countries (2023); "
        "IMF World Economic Outlook Database Appendix (April 2026)"
    )
    audit["grouping_basis"] = np.select(
        [
            audit["norrag_global_north"] & audit["imf_weo_april_2026_advanced"],
            audit["norrag_global_north"],
            audit["imf_weo_april_2026_advanced"],
        ],
        [
            "NORRAG Global North and IMF advanced",
            "NORRAG Global North",
            "IMF WEO advanced",
        ],
        default="Neither list; Global South",
    )
    return audit


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cities = pd.read_csv(input_csv(INPUT, "city_metadata.csv", "Global_group_city_audit_*.csv"))
    if "include_main_sample" in cities:
        cities = cities.loc[cities.include_main_sample.eq(True)]
    build_norrag_imf_crosswalk(cities).to_csv(OUT / "city_groups.csv", index=False)
