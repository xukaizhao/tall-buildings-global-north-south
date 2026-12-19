# Divergent pathways of tall-building development across the Global North and South

Analysis code for reconstructing tall-building inventories, analysing spatial and socioeconomic patterns, and producing the study figures.

## System requirements

- Python 3.13 and the package versions pinned in `requirements.txt`.
- The analysis code was developed and tested with Python 3.13.
- No GPU, cluster, or other non-standard hardware is required. A standard desktop or laptop is sufficient for the demo.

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
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The activation command above is for macOS/Linux shells. On Windows, activate the environment with the command appropriate to your shell (for example, `.venv\Scripts\activate.bat` in Command Prompt). A fresh dependency installation is estimated to take several minutes (approximately 2–10 minutes on a typical desktop with a broadband connection); installation time has not been benchmarked and varies with network speed and available binary wheels.

Place the analysis inputs in `inputs/` next to the scripts. Scripts write to `results/`.

```
.
├── *.py            analysis scripts
├── requirements.txt
├── demo.py            small standalone demonstration
├── demo_distances.csv synthetic building-level distances
├── demo_city_year.csv synthetic city-year panel
├── inputs/         analysis tables (not distributed here)
└── results/        generated output
```

## Demo on simulated data

The two `demo_*.csv` files contain entirely fictional observations for three synthetic cities: 36 building-distance observations and 36 city-year observations. They do not contain data obtained from any third-party sources or used in the manuscript. The demo calls the same core routines as the analysis scripts to calculate D90 and S20, select a stock–GDP curve by BIC, estimate OLS coefficients with HC3 standard errors and apply the Benjamini–Hochberg correction.

After installing the dependencies, run from the repository root:

```bash
python demo.py
```

The script prints summaries and writes two CSV files and one figure to `results/demo/`:

- `spatial_metrics.csv`: D90 and S20 for each synthetic city.
- `city_models.csv`: selected curve family, BIC, R-squared, OLS coefficient, robust standard error, two-sided p-value, degrees of freedom and adjusted q-value for each city.
- `demo_summary.png`: a three-panel figure showing reflected radial-density estimates and D90, selected stock–GDP growth curves with observed data, and OLS slopes with 95% confidence intervals.

Expected output (rounded):

| Synthetic city | D90 (km) |   S20 | Selected curve  | OLS slope |
| -------------- | -------: | ----: | --------------- | --------: |
| Demo A         |     3.46 | 0.551 | logistic        |    59.759 |
| Demo B         |    11.84 | 0.565 | exponential     |    71.571 |
| Demo C         |    10.00 | 0.654 | double logistic |    49.669 |

Minor numerical differences may occur across platforms or numerical libraries. The results demonstrate the methods on simulated data and do not reproduce the manuscript's reported numerical results.

## Suggested run order (study data)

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

Each script's actual requirements are listed below; the order above is only a guide. The inventory script produces initial tables under `results/inventory/data/`. The main figures use the corresponding final, checked study inputs under `inputs/`.

### Preparing your own socioeconomic input

The city-year panel is a CSV containing one row per city per year. For the association script, provide all 65 calendar years (1960–2024) for each city, leaving unavailable values blank. The core columns are:

- `city`, `year`, `country_std`, `global_group`: city identifiers, calendar year and group metadata. Optional display labels are `city_display` and `city_cn`.
- `stock_total`, `stock_non_residential`, `stock_residential`, `stock_mixed_use`: cumulative building counts.
- `gdp_per_capita_usd`: GDP per capita in current US dollars; `population_10k`: population in units of 10,000 residents; `national_urbanization`: national urban population share as a fraction between zero and one.
- `gdp_exact_year`, `population_exact_year`, `urbanization_exact_year`: Boolean indicators of source-supported observations. False indicates a year without a direct source observation.
- Where applicable, `population_tier` and `population_boundary` identify the source tier and geographical boundary of population values.

Save the panel as `inputs/city_year_panel.csv` for `associations.py`. For curve fitting, pass the appropriate city-year table to `fit_curves.py`; for example, `python fit_curves.py inputs/Figure4_source_panel.csv`. The fitter writes `curve_fits.csv`, `curve_candidates.csv` and `curve_eligibility.csv` to `results/`. To plot newly fitted trajectories, copy the selected and candidate tables to `inputs/Figure4_selected_city_curve_fits.csv` and `inputs/Figure4_all_candidate_curve_fits.csv`, respectively, before running `figure4.py`.

## Scripts

| Script                                             | Purpose                                                                                                | Inputs → outputs                                                                                                                                                                                                                                                             |
| -------------------------------------------------- | ------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `inventory.py`                                     | Build the initial city and building inventories                                                        | SkyscraperPage records, curated building inventory, `curated_city_sources.csv` and Guangzhou workbook in `inputs/buildings/`, plus municipal reference points in `inputs/city_centers/` → initial inventories. Group labels in these files precede the final classification. |
| `groups.py`                                        | Assign cities to the Global North and South groups, using NORRAG 2023 and IMF April 2026               | `inputs/city_metadata.csv` → `results/city_groups.csv`                                                                                                                                                                                                                       |
| `figure1.py`                                       | Reconstruct annual completions, calendar stocks and origin-aligned trajectories; run after `groups.py` | City and building masters → Fig. 1                                                                                                                                                                                                                                           |
| `radial_density.py`, `figure2.py`                  | Measure radial density and composition                                                                 | `inputs/Building_analysis_master_corrected_20261012.csv`, city groups and any reference-point updates → regenerated spatial tables in `results/spatial/` and Fig. 2. Functional composition is averaged with equal city weights across all radial bands.                     |
| `figure3.py`                                       | Map building locations over city basemaps                                                              | City and building masters, `inputs/figure3_panels.csv`, building point layers in `inputs/city_buildings/`, Esri map images in `inputs/figure3_basemaps/` → Fig. 3                                                                                                            |
| `fit_curves.py`, `figure4.py`                      | Fit candidate curves, then draw the stock–GDP trajectories                                             | `python fit_curves.py inputs/Figure4_source_panel.csv` → candidate fits; the figure reads the source panel, selected city fits and candidate fits → Fig. 4                                                                                                                   |
| `associations.py`, `figure5.py`                    | Estimate the stock–socioeconomic associations and draw the primary and sensitivity figures             | `python associations.py` on `inputs/city_year_panel.csv`, then `python groups.py` and `python figure5.py` → Fig. 5, Fig. S6                                                                                                                                                  |
| `figure_s1.py`, `figures_s2_s3.py`, `figure_s4.py` | Draw the sample map and regional comparisons                                                           | City group table, Natural Earth geometry, temporal scatter input, generated spatial classification and building master → Figs. S1–S4                                                                                                                                         |
| `figure_s5.py`                                     | Recompute intensity with updated municipal populations                                                 | 2024 intensity table and municipal population updates in `S5_new_population_sources_20261102.csv` → Fig. S5                                                                                                                                                                  |
| `gdp_sources.py`                                   | Harmonise GDP series and record their provenance                                                       | Transition panel, supplemental GDP series and World Bank response in `inputs/transitions/` → harmonised panel and source metadata                                                                                                                                            |
| `stock_transitions.py`                             | Fit the GDP–total-stock transition analysis                                                            | `results/city_groups.csv` and `inputs/transitions/Figure4_selected_city_curve_fits.csv` → Fig. S7. Place the full Figure 4 fits in `inputs/` and the transition-analysis subset in `inputs/transitions/`.                                                                    |

## Spatial inputs

Run `groups.py` and then `radial_density.py` before drawing Fig. 2 or Fig. S3. The municipal reference-point update table, `inputs/spatial_reference_points.csv`, has columns `city`, `latitude` and `longitude` (WGS 84). When this table is supplied, the script recalculates distances for those cities from the building coordinates. A previously corrected building master with those distances already recorded can also be used. The spatial classification uses each city's valid building distances and assigns D90 values at the sample median to the smaller-footprint classes.


## Map and inventory configuration

`inputs/figure3_panels.csv` lists the cities in display order within each region. It has columns `city` and `point_layer`. Leave `point_layer` empty to read that city's coordinates from the building master. Otherwise give the filename relative to `inputs/city_buildings/`.

`inputs/buildings/curated_city_sources.csv` specifies the coverage of the curated inventory with columns `city`, `country`, `center_layer`, `id_prefix` and `source_cohort`. The last two fields preserve identifiers used by the source inventory. The reference-point layers are relative to `inputs/city_centers/`.

## Data

The scripts require the privately compiled inventory, panel and figure input tables, which are not included here. See the article for the original data sources. Only source code, repository documentation and the two explicitly whitelisted fictional demo datasets are tracked. Full numerical reproduction of the manuscript requires the corresponding study-specific inputs, which are not distributed in this repository.

Where city-level GDP observations were unavailable, documented regional or national GDP per capita series were used as proxies; the source-processing code preserves information on their geographical scale and provenance.

## License

The analysis software and included synthetic demonstration files are released under the [MIT License](LICENSE). The license does not grant rights to third-party datasets or map products used in the study.

## Citation

Please cite the article when using this code. The full reference will be added here once the paper is published. Questions and bug reports are welcome through the issue tracker.
