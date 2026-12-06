# Divergent pathways of tall-building development across the Global North and South

Python code for reconstructing tall-building inventories, analysing spatial and socioeconomic patterns, and producing the study figures.

Abstract
Tall buildings concentrate people, capital and prestige on scarce land, yet whether Global South cities follow pathways pioneered in the Global North or diverge remains unclear. Here we analyze timing, locations and uses of 26,196 buildings at least 100 m tall completed by 2025 across 149 cities. Southern cities started later but accumulated stock faster at lower GDP per capita and across wider urbanization ranges. Their mean stock overtook the Northern average in 2013, standing 30.5% higher by 2025, but annual completions fell 39.8% from 2010–2019 to 2020–2024. Compact footprints (90% within 8.18 km) characterize 71.2% of Northern cities, whereas 67.5% of Southern cities span larger areas. Construction shifted from non-residential to residential and mixed uses, especially residential in the South and mixed use in the North. Southern verticalization is not a replay of Northern commercial skylines, but a wider, more residential expansion shaped by rapid urbanization and local institutions.

Tested with Python 3.13. Install the packages with `python -m pip install -r requirements.txt`. Place the analysis inputs in `inputs/` next to the scripts. Scripts write to `results/`. The scripts require the privately compiled inventory, panel and figure input tables. See the article for the original data sources.

| Script | Inputs and output |
|---|---|
| `inventory.py` | Reads the SkyscraperPage records, curated 22-city inventory and Guangzhou workbook in `inputs/buildings/`, plus municipal reference points in `inputs/city_centers/`. Writes the initial city and building inventories. Historical group labels in these files precede the final classification. |
| `groups.py` | Reads `Global_group_city_audit_149.csv` and writes `results/city_groups.csv` using NORRAG 2023 and IMF April 2026. |
| `figure1.py` | Run after `groups.py`. Reconstructs annual completions, calendar stocks and origin-aligned trajectories from the city and building masters. |
| `radial_density.py`, `figure2.py` | Read `inputs/Building_analysis_master_corrected_20261012.csv` and the classification table in `inputs/spatial/`. The figure also reads the city master and the city density, distance and composition tables. The innermost radial band of configuration II uses building weights. Other bands use equal-city means. |
| `figure3.py` | Reads the city and building masters, building point layers in `inputs/city_buildings/` and Esri map images in `inputs/figure3_basemaps/`. |
| `fit_curves.py`, `figure4.py` | Run `python fit_curves.py inputs/Figure4_source_panel.csv` to fit candidate curves. The figure reads the source panel, selected city fits and candidate fits for Figure 4. |
| `associations.py`, `figure5.py` | Run `python associations.py` on `City_year_panel_149_cities_1960_2024.csv`, then `python groups.py` and `python figure5.py` for the primary and sensitivity figures (Fig. 5 and Fig. S6). |
| `figure_s1.py`, `figures_s2_s3.py`, `figure_s4.py` | Use the city group table, Natural Earth geometry, continental scatter tables and building master to draw the sample map and regional comparisons. |
| `figure_s5.py` | Reads the 2024 intensity table and four municipal population updates in `S5_new_population_sources_20261102.csv`. |
| `gdp_sources.py` | Reads the transition panel, supplemental GDP series and World Bank response in `inputs/transitions/`. Writes the harmonized panel and source metadata. |
| `stock_transitions.py` | Uses `results/city_groups.csv` and the transition-analysis fits in `inputs/transitions/Figure4_selected_city_curve_fits.csv` (92 GDP total-stock fits). The Figure 4 input of the same name belongs in `inputs/` (126 GDP total-stock fits). |
