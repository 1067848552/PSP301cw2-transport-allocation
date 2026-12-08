# Privacy, Explainability and Bias in AI-Driven Transport Allocation

Reproduction code for the experiments reported in coursework 2. The analysis uses 2023
NYC yellow-taxi trip records aggregated to a daily-hourly-zone panel, plus the official
taxi zone lookup and Census population figures.

## Layout

- `exp_00_build.py` - panel construction and k-anonymity histograms
- `exp_02b_suppression.py` - k=5 suppression by borough
- `exp_03_model.py` - temporal/spatial extrapolation and SHAP attribution
- `exp_06_gates.py` - three-gate backtest
- `exp_07_population.py` - population normalisation
- `exp_08_allocation.py` - allocation simulation with a coverage floor
- `exp_09_visibility.py` - lag counterfactual
- `exp_10_shap_exact.py` - TreeSHAP additivity check
- `fig1_shap.py`, `fig2_monthly.py`, `fig3_pipeline.py` - figure generation
- `make_docx.py` - assembles tables and figures into a Word document
- `data/` - taxi zone lookup
- `output/` - intermediate panel and all result files

## Requirements

Python 3.9+, `numpy`, `pandas`, `xgboost`, `scikit-learn`, `matplotlib`, `python-docx`.

## Data sources

| Source | Used for | URL |
|---|---|---|
| NYC TLC 2023 Yellow Taxi Trip Records | panel construction | https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page |
| TLC Taxi Zone Lookup Table | zone-to-borough mapping | https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv |
| NYC Dept. of City Planning, Population Projections | borough population | https://www.nyc.gov/site/planning/data-maps/nyc-population/population-facts.page |
| UN Sustainable Development Goal 11.2 | project framing | https://sdgs.un.org/goals/goal11 |

`data/taxi_zone_lookup.csv` is included. `output/panel_2023.parquet` is included so that
all downstream experiments run without the raw trip-level data. Only `exp_00_build.py`
needs the full 2023 trip records; it downloads monthly Parquet files from the TLC page
and writes the panel.
