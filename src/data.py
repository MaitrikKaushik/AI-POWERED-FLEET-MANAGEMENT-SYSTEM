"""Dataset loading, validation and chronological feature engineering."""
from pathlib import Path
import pandas as pd
import numpy as np

REQUIRED_COLUMNS = ["Date", "Scheduled_Time", "Trip_ID", "Stop_ID", "Passenger_Count"]

def _parse_scheduled_time(value):
    """Parse Excel fractions, timedeltas and HH:MM[:SS] strings."""
    if pd.isna(value):
        return pd.NaT
    if isinstance(value, (int, float, np.integer, np.floating)):
        return pd.to_timedelta(float(value), unit="D")
    text = str(value).strip()
    # Excel sometimes serialises times as HH:MM:SS or as a full datetime.
    parsed = pd.to_timedelta(text, errors="coerce")
    if pd.isna(parsed):
        try:
            parsed = pd.to_timedelta(pd.to_datetime(text).strftime("%H:%M:%S"))
        except (ValueError, TypeError):
            return pd.NaT
    return parsed

def load_dataset(path):
    """Load CSV/XLSX and validate the columns required by the supplied notebooks."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError("Supported dataset formats are .xlsx, .xls and .csv")

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Scheduled_Time"] = df["Scheduled_Time"].apply(_parse_scheduled_time)
    df["Passenger_Count"] = pd.to_numeric(df["Passenger_Count"], errors="coerce")
    df["Stop_ID"] = df["Stop_ID"].astype("string")
    df["Trip_ID"] = df["Trip_ID"].astype("string")
    df = df.dropna(subset=REQUIRED_COLUMNS).copy()
    df = df[df["Passenger_Count"] >= 0].copy()
    df["timestamp"] = df["Date"].dt.normalize() + df["Scheduled_Time"]
    df = df.sort_values(["timestamp", "Trip_ID"], kind="stable").reset_index(drop=True)

    if len(df) < 10:
        raise ValueError("At least 10 valid records are required for a chronological train/test split.")
    if df["timestamp"].nunique() < 2:
        raise ValueError("At least two distinct timestamps are required.")
    return df

def chronological_split(df, train_fraction=0.80):
    """Split on a timestamp boundary so identical timestamps cannot cross partitions."""
    if not 0.5 <= train_fraction < 1:
        raise ValueError("train_fraction must be in [0.5, 1).")
    unique_times = np.sort(df["timestamp"].dropna().unique())
    boundary_idx = min(int(len(unique_times) * train_fraction), len(unique_times) - 1)
    boundary = pd.Timestamp(unique_times[boundary_idx])
    train = df[df["timestamp"] < boundary].copy()
    test = df[df["timestamp"] >= boundary].copy()
    if train.empty or test.empty:
        raise ValueError("Chronological split produced an empty partition.")
    return train.reset_index(drop=True), test.reset_index(drop=True), boundary

def add_historical_stop_mean(train, test):
    """
    Build a leakage-aware historical feature.
    Each training row uses only earlier records; test rows use training-period
    stop means. A training row with no prior observations receives 0.
    """
    train = train.copy()
    test = test.copy()
    global_sum, global_count = 0.0, 0
    stop_sums, stop_counts = {}, {}
    historical = []

    # Features for every row at a timestamp are calculated before any target
    # from that timestamp is added to the history.
    for _, group in train.groupby("timestamp", sort=True):
        for row in group.itertuples(index=False):
            stop = str(row.Stop_ID)
            if stop_counts.get(stop, 0):
                feature = stop_sums[stop] / stop_counts[stop]
            elif global_count:
                feature = global_sum / global_count
            else:
                feature = 0.0
            historical.append(feature)

        for row in group.itertuples(index=False):
            stop = str(row.Stop_ID)
            value = float(row.Passenger_Count)
            stop_sums[stop] = stop_sums.get(stop, 0.0) + value
            stop_counts[stop] = stop_counts.get(stop, 0) + 1
            global_sum += value
            global_count += 1

    train["Historical_Stop_Mean"] = historical
    global_mean = global_sum / global_count if global_count else 0.0
    stop_means = {k: stop_sums[k] / stop_counts[k] for k in stop_sums}
    test["Historical_Stop_Mean"] = (
        test["Stop_ID"].astype(str).map(stop_means).fillna(global_mean)
    )
    return train, test
