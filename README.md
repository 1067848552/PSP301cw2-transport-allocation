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

## Data

`output/panel_2023.parquet` is included so that all downstream experiments run
without the raw trip-level data. `exp_00_build.py` requires the full 2023 TLC
trip records (available from NYC Open Data) and writes this panel.
