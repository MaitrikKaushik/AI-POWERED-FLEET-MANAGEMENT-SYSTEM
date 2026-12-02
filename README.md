# AI-Powered Smart Fleet Optimisation
## Passenger Demand Prediction — Academic Project Module

This repository contains the passenger-demand prediction module from a larger academic Smart Fleet Optimisation project. The individual scope represented here is **Module 1: Passenger Demand Prediction**. It does not claim ownership of the other team modules.

### Objective
Predict the expected passenger count for a bus service/stop using historical passenger-demand information. The supplied notebooks identify:

- **Target:** `Passenger_Count`
- **Engineered input:** `Historical_Stop_Mean`
- **Problem type:** Supervised regression
- **Validation:** Chronological train/test split (default 80:20)
- **Models compared:** Linear Regression, Polynomial Regression, KNN, Decision Tree, Random Forest and SVR

### Repository structure

```text
smart-fleet-passenger-demand-prediction/
├── data/
│   ├── sample/                 # Synthetic smoke-test data only
│   └── README.md
├── notebooks/
│   └── original_submissions/   # Uploaded notebooks retained for reference
├── results/                    # Generated outputs (not committed)
├── src/
│   ├── data.py                 # Loading, validation, chronological split, feature engineering
│   ├── models.py               # Model definitions and evaluation
│   └── plots.py                # Evaluation plots
├── tests/
├── train.py                    # End-to-end training and model comparison
├── predict.py                  # Single-value prediction using saved model
└── requirements.txt
```

### Dataset requirements

The original dataset was not included with the two uploaded notebooks. Add your authorised dataset as:

`data/FINAL_CLEANED_ENCODED_DATASET.xlsx`

or provide a CSV path using `--data`.

Required columns:

| Column | Meaning |
|---|---|
| `Date` | Service date |
| `Scheduled_Time` | Scheduled service time |
| `Trip_ID` | Trip identifier |
| `Stop_ID` | Stop identifier |
| `Passenger_Count` | Observed passenger count (target) |

The loader accepts `.xlsx`, `.xls` and `.csv`. It parses dates/times, converts passenger counts to numeric, removes invalid required rows and sorts chronologically.

### Setup

Python 3.10+ is recommended.

```bash
# Windows PowerShell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Run the complete experiment

```bash
python train.py --data data/FINAL_CLEANED_ENCODED_DATASET.xlsx
```

For a CSV:

```bash
python train.py --data path/to/dataset.csv
```

The pipeline writes these artifacts to `results/`:

- `algorithm_comparison.csv` — MAE, MSE, RMSE and R² for each model
- `model_predictions.csv` — actual and predicted test values
- `best_passenger_demand_model.joblib` — fitted best model
- `run_summary.json` — split details and selected model
- `mae_comparison.png`, `rmse_comparison.png`, `r2_comparison.png`
- `actual_vs_predicted_best_model.png`

The best model is selected by **lowest test RMSE**. This is an experiment-selection rule, not a guarantee that the model will generalise to every route or future period.

### Make a prediction

After training:

```bash
python predict.py --historical-stop-mean 35.5
```

This interface expects a historical stop mean that has been computed from appropriate prior observations. It is a small inference demonstration, not a complete live fleet prediction service.

### Methodology and validation notes

1. Records are ordered by combined date and scheduled time.
2. The split boundary is selected from unique timestamps. Records sharing a timestamp remain in the same partition.
3. The historical stop feature for each training row uses only earlier training observations. Test rows use stop-level averages calculated from the training period.
4. The target `Passenger_Count` is not included as a model input.
5. Metrics are computed on the held-out chronological test partition.

**Important limitation:** This is a one-feature baseline. It does not yet use route, weather, day-of-week, season, holidays, or time-of-day features. It should not be described as a fully featured passenger-demand forecasting system. The supplied notebook outputs reported approximately R² 0.9407 for the final Linear Regression notebook and 0.9406 for its separate comparison notebook; those are historical outputs from the uploaded notebooks, not results reproduced by this cleaned pipeline. The cleaned pipeline uses a consistent timestamp-based split and leakage-aware feature calculation, so its metrics may differ.

### Original notebooks

The two uploaded notebooks are preserved in `notebooks/original_submissions/` for traceability. They were Google Colab-oriented, relied on interactive file upload and contained a repeated evaluation cell. The Python pipeline in this repository is the cleaned, reusable implementation.

### Responsible reporting

- Clearly label the project as an academic team project and state that your contribution was passenger demand prediction.
- Do not claim the other fleet modules unless you personally implemented them.
- Do not publish restricted or personally identifiable data.
- Do not quote the original notebook metrics as metrics of this cleaned pipeline. Run it on the final approved dataset first.
