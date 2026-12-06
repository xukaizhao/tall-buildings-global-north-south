"""Harmonize GDP per capita series and geographic proxies for the transition analysis."""

from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "inputs/transitions"
OUT = ROOT / "results/transitions"
CHANGED = ["Paris", "São Paulo", "Toronto", "Doha", "Kuwait City"]
WBURL = "https://api.worldbank.org/v2/country/QAT;KWT/indicator/NY.GDP.PCAP.CD?date=1960:2024&format=json&per_page=1000"


def expanded_panel():
    p = pd.read_csv(INPUT / "City_year_panel_primary_fit_input.csv")
    old = p.copy()
    recovered = pd.read_csv(INPUT / "Retrieved_city_GDP_per_capita_candidates.csv")
    rows = []
    for r in recovered.itertuples():
        rows.append(
            dict(
                city=r.city,
                year=r.year,
                value=r.gdp_per_capita_usd,
                geography=r.source_geography,
                source_url=r.source_url,
                source="Official GDP series; annual World Bank FX; " + r.caveat,
                scope="city_or_metro",
                caveat=r.caveat,
                verification="official_series"
                if r.city != "Toronto"
                else "official_recommended_population_table_vintage_check_pending",
            )
        )
    payload = json.loads(
        (INPUT / "WorldBank_QAT_KWT_GDPpc_current_USD.json").read_text()
    )
    assert payload[0]["pages"] == 1 and len(payload[1]) == payload[0]["total"]
    for r in payload[1]:
        if r["value"] is None:
            continue
        assert r["indicator"]["id"] == "NY.GDP.PCAP.CD"
        country = r["countryiso3code"]
        city = {"QAT": "Doha", "KWT": "Kuwait City"}[country]
        rows.append(
            dict(
                city=city,
                year=int(r["date"]),
                value=r["value"],
                geography=r["country"]["value"]
                + " national economy, used as city proxy",
                source_url=WBURL,
                source="World Bank NY.GDP.PCAP.CD, current USD; national GDP per capita proxy",
                scope="national_proxy",
                caveat="National GDP per capita used as a city proxy.",
                verification="official_country_value_city_proxy",
            )
        )
    receipt = pd.DataFrame(rows).sort_values(["city", "year"])
    assert not receipt.duplicated(["city", "year"]).any() and receipt.value.gt(0).all()
    p["gdp_recalculation_scope"] = "inherited_city_or_metro_record"
    p["gdp_recalculation_caveat"] = ""
    p["gdp_recalculation_verification"] = "inherited_source"
    p.loc[p.city.isin(CHANGED), "gdp_per_capita_usd"] = np.nan
    p.loc[p.city.isin(CHANGED), "gdp_exact_year"] = False
    for r in receipt.itertuples():
        mask = p.city.eq(r.city) & p.year.eq(r.year)
        assert mask.sum() == 1
        p.loc[
            mask,
            [
                "gdp_per_capita_usd",
                "gdp_boundary_definition",
                "gdp_source",
                "gdp_source_url",
                "gdp_recalculation_scope",
                "gdp_recalculation_caveat",
                "gdp_recalculation_verification",
            ],
        ] = [
            r.value,
            r.geography,
            r.source,
            r.source_url,
            r.scope,
            r.caveat,
            r.verification,
        ]
        p.loc[mask, "gdp_exact_year"] = True
        p.loc[mask, "gdp_status"] = "recovered_official_series_or_proxy"
        p.loc[mask, "gdp_confidence"] = r.verification
        p.loc[mask, "gdp_source_coherent_eligible"] = (
            r.scope == "city_or_metro" and r.city != "Toronto"
        )
        p.loc[mask, "gdp_origin"] = "recovered_or_proxy"
        p.loc[mask, "gdp_spatial_level"] = r.scope
        p.loc[mask, "gdp_tier"] = (
            "national_proxy" if r.scope == "national_proxy" else "city_metro_direct"
        )
    mask = p.city.eq("Pattaya")
    p.loc[mask, "gdp_recalculation_scope"] = "province_proxy"
    p.loc[mask, "gdp_recalculation_caveat"] = (
        "Chonburi province GPP per capita, used as the Pattaya proxy for 2020."
    )
    p.loc[mask, "gdp_recalculation_verification"] = (
        "inherited_province_value_city_proxy"
    )
    p.loc[mask, "gdp_tier"] = "regional_proxy"
    p.loc[mask, "gdp_spatial_level"] = "province_proxy"
    p["gdp_recalculation_eligible"] = p.gdp_per_capita_usd.notna()
    p["complete_socioeconomic"] = (
        p[["gdp_per_capita_usd", "population_10k", "national_urbanization"]]
        .notna()
        .all(axis=1)
    )
    for c in [
        "stock_total",
        "stock_residential",
        "stock_non_residential",
        "stock_mixed_use",
        "population_10k",
        "national_urbanization",
        "global_group",
        "year",
        "city",
    ]:
        assert p[c].equals(old[c]), c
    keep = ~p.city.isin(CHANGED)
    assert p.loc[keep, "gdp_per_capita_usd"].equals(old.loc[keep, "gdp_per_capita_usd"])
    assert not p.duplicated(["city", "year"]).any()
    return p, receipt


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    panel, sources = expanded_panel()
    panel.to_csv(OUT / "gdp_panel.csv", index=False)
    sources.to_csv(OUT / "gdp_sources.csv", index=False)
