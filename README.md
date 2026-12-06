# Divergent pathways of tall-building development across the Global North and South

Analysis code for reconstructing tall-building inventories, analysing spatial and socioeconomic patterns, and producing the study figures.

<small>Python 3.13 · 17 analysis scripts · 149 cities · 26,196 buildings</small>

## Abstract

> Tall buildings concentrate people, capital and prestige on scarce land, yet whether Global South cities follow pathways pioneered in the Global North or diverge remains unclear. Here we analyze timing, locations and uses of 26,196 buildings at least 100 m tall completed by 2025 across 149 cities. Southern cities started later but accumulated stock faster at lower GDP per capita and across wider urbanization ranges. Their mean stock overtook the Northern average in 2013, standing 30.5% higher by 2025, but annual completions fell 39.8% from 2010–2019 to 2020–2024. Compact footprints (90% within 8.18 km) characterize 71.2% of Northern cities, whereas 67.5% of Southern cities span larger areas. Construction shifted from non-residential to residential and mixed uses, especially residential in the South and mixed use in the North. Southern verticalization is not a replay of Northern commercial skylines, but a wider, more residential expansion shaped by rapid urbanization and local institutions.

## Workflow

`groups.py` writes `results/city_groups.csv`, which every downstream script reads.

```
inventory.py ─► groups.py ─┬─► figure1.py
                           ├─► radial_density.py ─► figure2.py
                           ├─► figure3.py
                           ├─► fit_curves.py ─► figure4.py
                           ├─► associations.py ─► figure5.py      Fig. 5, Fig. S6
                           ├─► figure_s1.py · figures_s2_s3.py · figure_s4.py
                           └─► figure_s5.py

gdp_sources.py ─► stock_transitions.py                              Fig. S7
```

## Setup

```bash
python -m pip install -r requirements.txt
```

Place the analysis inputs in `inputs/` next to the scripts; scripts write to `results/`.

```
.
├── *.py            17 analysis scripts
├── requirements.txt
├── inputs/         analysis tables (not distributed here)
└── results/        generated output
```

## Suggested run order

```bash
# inventories and city groups
python inventory.py
python groups.py

# main figures
python figure1.py
python radial_density.py
python figure2.py
python figure3.py
python fit_curves.py inputs/Figure4_source_panel.csv
python figure4.py
python associations.py
python groups.py            # refresh the group table before Fig. 5
python figure5.py

# supplementary figures
python figure_s1.py
python figures_s2_s3.py
python figure_s4.py
python figure_s5.py

# transition analysis
python gdp_sources.py
python stock_transitions.py
```

Each script's actual requirements are listed below; the order above is only a guide.

## Scripts

| Script | Purpose | Inputs → outputs |
|---|---|---|
| `inventory.py` | Build the initial city and building inventories | SkyscraperPage records, curated 22-city inventory and Guangzhou workbook in `inputs/buildings/`, plus municipal reference points in `inputs/city_centers/` → initial inventories. Group labels in these files precede the final classification. |
| `groups.py` | Assign cities to the Global North and South groups, using NORRAG 2023 and IMF April 2026 | `Global_group_city_audit_149.csv` → `results/city_groups.csv` |
| `figure1.py` | Reconstruct annual completions, calendar stocks and origin-aligned trajectories; run after `groups.py` | City and building masters → Fig. 1 |
| `radial_density.py`, `figure2.py` | Measure radial density and composition | `inputs/Building_analysis_master_corrected_20261012.csv`, the classification table in `inputs/spatial/`, the city master and the city density, distance and composition tables → Fig. 2. The innermost radial band of configuration II uses building weights; other bands use equal-city means. |
| `figure3.py` | Map building locations over city basemaps | City and building masters, building point layers in `inputs/city_buildings/`, Esri map images in `inputs/figure3_basemaps/` → Fig. 3 |
| `fit_curves.py`, `figure4.py` | Fit candidate curves, then draw the stock–GDP trajectories | `python fit_curves.py inputs/Figure4_source_panel.csv` → candidate fits; the figure reads the source panel, selected city fits and candidate fits → Fig. 4 |
| `associations.py`, `figure5.py` | Estimate the stock–socioeconomic associations and draw the primary and sensitivity figures | `python associations.py` on `City_year_panel_149_cities_1960_2024.csv`, then `python groups.py` and `python figure5.py` → Fig. 5, Fig. S6 |
| `figure_s1.py`, `figures_s2_s3.py`, `figure_s4.py` | Draw the sample map and regional comparisons | City group table, Natural Earth geometry, continental scatter tables, building master → Figs. S1–S4 |
| `figure_s5.py` | Recompute intensity with updated municipal populations | 2024 intensity table and four municipal population updates in `S5_new_population_sources_20261102.csv` → Fig. S5 |
| `gdp_sources.py` | Harmonise GDP series and record their provenance | Transition panel, supplemental GDP series and World Bank response in `inputs/transitions/` → harmonised panel and source metadata |
| `stock_transitions.py` | Fit the GDP–total-stock transition analysis | `results/city_groups.csv` and `inputs/transitions/Figure4_selected_city_curve_fits.csv` (92 GDP total-stock fits) → Fig. S7. The Figure 4 input of the same name in `inputs/` holds 126 fits. |

## Data

The scripts require the privately compiled inventory, panel and figure input tables, which are not included here. See the article for the original data sources. Only code and repository documentation are tracked: `.gitignore` whitelists `*.py`, `README.md` and `requirements.txt`.

## Citation

Please cite the article when using this code. The full reference will be added here once the paper is published. Questions and bug reports are welcome through the issue tracker.
