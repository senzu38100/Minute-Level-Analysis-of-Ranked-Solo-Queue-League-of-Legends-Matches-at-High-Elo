# Minute-Level Analysis of Ranked Solo Queue Matches at High Elo

Paper: [main.pdf](paper/main.pdf)

This repository contains the code and data pipeline used to produce the results
in the paper above.
Raw data were extracted using the official riot API.


## Repository structure
- `src/scripts/`: reproducible pipeline scripts
- `data/raw_example/`: one example Riot timeline JSON
- `paper/`: LaTeX source + figures + PDF

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```


## REPRODUCTIBILITY

Build the minute-level dataset from raw data, then match-level features, then run baselines, train the final model, and generate figures.


python src/scripts/build_dataset.py \
  --input-dir data/raw_example \
  --output-csv matches_minute_granulated.csv

python src/scripts/build_features.py \
  --input-csv matches_minute_granulated.csv \
  --output-csv matches_features.csv

python src/scripts/run_temporal_baselines.py \
  --input-csv matches_features.csv \
  --out-csv baseline_results.csv

python src/scripts/train_model.py \
  --input-csv matches_features.csv \
  --model-out model.joblib \
  --preds-out test_predictions.csv

python src/scripts/shap.py \
  --model model.joblib \
  --features-csv matches_features.csv \
  --summary-plot shap_summary.png

python src/scripts/prediction_curve.py \
  --preds-csv test_predictions.csv \
  --roc-out roc_curve.png \
  --calib-out calibration_curve.png

