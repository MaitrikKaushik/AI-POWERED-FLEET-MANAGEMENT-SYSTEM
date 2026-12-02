"""Train and compare passenger-demand regression models."""
import argparse
import json
from pathlib import Path
import joblib
import pandas as pd

from src.data import load_dataset, chronological_split, add_historical_stop_mean
from src.models import compare_models
from src.plots import save_comparison_plots

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/FINAL_CLEANED_ENCODED_DATASET.xlsx",
                        help="Path to source .xlsx or .csv dataset")
    parser.add_argument("--output", default="results", help="Output directory")
    parser.add_argument("--train-fraction", type=float, default=0.80)
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    df = load_dataset(args.data)
    train, test, boundary = chronological_split(df, args.train_fraction)
    train, test = add_historical_stop_mean(train, test)

    X_train = train[["Historical_Stop_Mean"]]
    X_test = test[["Historical_Stop_Mean"]]
    y_train, y_test = train["Passenger_Count"], test["Passenger_Count"]

    results, models, predictions = compare_models(X_train, y_train, X_test, y_test)
    results.to_csv(output / "algorithm_comparison.csv", index=False)

    pred_df = pd.DataFrame({
        "Timestamp": test["timestamp"].astype(str),
        "Trip_ID": test["Trip_ID"],
        "Stop_ID": test["Stop_ID"],
        "Actual_Passenger_Count": y_test.to_numpy(),
        "Historical_Stop_Mean": X_test["Historical_Stop_Mean"].to_numpy(),
    })
    for name, pred in predictions.items():
        safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        pred_df[f"Predicted_{safe_name}"] = pred
    pred_df.to_csv(output / "model_predictions.csv", index=False)

    best_name = results.iloc[0]["Algorithm"]
    joblib.dump({
        "model": models[best_name],
        "feature_names": ["Historical_Stop_Mean"],
        "model_name": best_name,
        "training_boundary": str(boundary),
    }, output / "best_passenger_demand_model.joblib")

    save_comparison_plots(results, predictions, y_test, output)
    summary = {
        "dataset_rows_after_validation": int(len(df)),
        "training_rows": int(len(train)),
        "testing_rows": int(len(test)),
        "train_fraction_requested": args.train_fraction,
        "test_period_starts_at": str(boundary),
        "best_model_by_rmse": best_name,
        "best_model_metrics": results.iloc[0].to_dict(),
        "feature": "Historical_Stop_Mean",
        "target": "Passenger_Count",
    }
    (output / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(results.round(4).to_string(index=False))
    print(f"\\nBest model: {best_name}")
    print(f"Artifacts saved in: {output.resolve()}")

if __name__ == "__main__":
    main()
