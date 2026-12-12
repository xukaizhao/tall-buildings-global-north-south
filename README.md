# Divergent pathways of tall-building development across the Global North and South

Analysis code for reconstructing tall-building inventories, analysing spatial and socioeconomic patterns, and producing the study figures.

Tested with Python 3.13.

## Workflow

`groups.py` writes `results/city_groups.csv`, which the regional analyses use.

```
groups.py ─┬─► figure1.py
           ├─► radial_density.py ─┬─► figure2.py
           │                     └─► figures_s2_s3.py
           ├─► figure3.py
           ├─► fit_curves.py ─► figure4.py
           ├─► associations.py ─► figure5.py
           └─► figure_s1.py · figure_s4.py · figure_s5.py

gdp_sources.py ─► stock_transitions.py                              Fig. S7
```

## Setup

```bash
python -m pip install -r requirements.txt
```

Place the analysis inputs in `inputs/` next to the scripts. Scripts write to `results/`.

```
.
├── *.py            analysis scripts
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
| `inventory.py` | Build the initial city and building inventories | SkyscraperPage records, curated building inventory, `curated_city_sources.csv` and Guangzhou workbook in `inputs/buildings/`, plus municipal reference points in `inputs/city_centers/` → initial inventories. Group labels in these files precede the final classification. |
| `groups.py` | Assign cities to the Global North and South groups, using NORRAG 2023 and IMF April 2026 | `inputs/city_metadata.csv` → `results/city_groups.csv` |
| `figure1.py` | Reconstruct annual completions, calendar stocks and origin-aligned trajectories; run after `groups.py` | City and building masters → Fig. 1 |
| `radial_density.py`, `figure2.py` | Measure radial density and composition | `inputs/Building_analysis_master_corrected_20261012.csv`, city groups and any reference-point updates → regenerated spatial tables in `results/spatial/` and Fig. 2. The innermost radial band of configuration II uses building weights; other bands use equal-city means. |
| `figure3.py` | Map building locations over city basemaps | City and building masters, `inputs/figure3_panels.csv`, building point layers in `inputs/city_buildings/`, Esri map images in `inputs/figure3_basemaps/` → Fig. 3 |
| `fit_curves.py`, `figure4.py` | Fit candidate curves, then draw the stock–GDP trajectories | `python fit_curves.py inputs/Figure4_source_panel.csv` → candidate fits; the figure reads the source panel, selected city fits and candidate fits → Fig. 4 |
| `associations.py`, `figure5.py` | Estimate the stock–socioeconomic associations and draw the primary and sensitivity figures | `python associations.py` on `inputs/city_year_panel.csv`, then `python groups.py` and `python figure5.py` → Fig. 5, Fig. S6 |
| `figure_s1.py`, `figures_s2_s3.py`, `figure_s4.py` | Draw the sample map and regional comparisons | City group table, Natural Earth geometry, temporal scatter input, generated spatial classification and building master → Figs. S1–S4 |
| `figure_s5.py` | Recompute intensity with updated municipal populations | 2024 intensity table and municipal population updates in `S5_new_population_sources_20261102.csv` → Fig. S5 |
| `gdp_sources.py` | Harmonise GDP series and record their provenance | Transition panel, supplemental GDP series and World Bank response in `inputs/transitions/` → harmonised panel and source metadata |
| `stock_transitions.py` | Fit the GDP–total-stock transition analysis | `results/city_groups.csv` and `inputs/transitions/Figure4_selected_city_curve_fits.csv` → Fig. S7. Place the full Figure 4 fits in `inputs/` and the transition-analysis subset in `inputs/transitions/`. |

## Spatial inputs

Run `groups.py` and then `radial_density.py` before drawing Fig. 2 or Fig. S3. The municipal reference-point update table, `inputs/spatial_reference_points.csv`, has columns `city`, `latitude` and `longitude` (WGS 84). When this table is supplied, the script recalculates distances for those cities from the building coordinates. A previously corrected building master with those distances already recorded can also be used. The spatial classification uses each city's valid building distances and assigns D90 values at the sample median to the smaller-footprint classes.

## Map and inventory configuration

`inputs/figure3_panels.csv` lists the cities in display order within each region. It has columns `city` and `point_layer`. Leave `point_layer` empty to read that city's coordinates from the building master. Otherwise give the filename relative to `inputs/city_buildings/`.

`inputs/buildings/curated_city_sources.csv` specifies the coverage of the curated inventory with columns `city`, `country`, `center_layer`, `id_prefix` and `source_cohort`. The last two fields preserve identifiers used by the source inventory. The reference-point layers are relative to `inputs/city_centers/`.

## Data

The scripts require the privately compiled inventory, panel and figure input tables, which are not included here. See the article for the original data sources. Only code and repository documentation are tracked. `.gitignore` whitelists `*.py`, `README.md` and `requirements.txt`.

## Citation

Please cite the article when using this code. The full reference will be added here once the paper is published. Questions and bug reports are welcome through the issue tracker.
