"""Predict passenger demand from a stop's historical mean passenger count."""
import argparse
import joblib
import pandas as pd

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="results/best_passenger_demand_model.joblib")
    parser.add_argument("--historical-stop-mean", type=float, required=True)
    args = parser.parse_args()

    bundle = joblib.load(args.model)
    model = bundle["model"]
    X = pd.DataFrame({"Historical_Stop_Mean": [args.historical_stop_mean]})
    prediction = float(model.predict(X)[0])
    print(f"Model: {bundle.get('model_name', 'Unknown')}")
    print(f"Predicted passenger count: {max(0, prediction):.2f}")

if __name__ == "__main__":
    main()
