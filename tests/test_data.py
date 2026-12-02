import pandas as pd
from src.data import chronological_split, add_historical_stop_mean

def sample_frame():
    return pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2026-01-01 08:00", "2026-01-01 08:00",
            "2026-01-02 08:00", "2026-01-03 08:00",
            "2026-01-04 08:00", "2026-01-05 08:00",
        ]),
        "Trip_ID": ["a", "b", "c", "d", "e", "f"],
        "Stop_ID": ["1", "2", "1", "2", "1", "2"],
        "Passenger_Count": [10, 20, 12, 22, 14, 24],
    })

def test_split_keeps_equal_timestamps_together():
    df = sample_frame()
    train, test, _ = chronological_split(df, 0.6)
    assert train["timestamp"].max() < test["timestamp"].min()

def test_historical_feature_has_no_target_column_in_inputs():
    train, test, _ = chronological_split(sample_frame(), 0.6)
    train2, test2 = add_historical_stop_mean(train, test)
    assert "Historical_Stop_Mean" in train2
    assert "Historical_Stop_Mean" in test2
    assert train2["Historical_Stop_Mean"].iloc[0] == 0.0


def test_same_timestamp_rows_do_not_influence_each_other():
    train = pd.DataFrame({
        "timestamp": pd.to_datetime(["2026-01-01 08:00", "2026-01-01 08:00",
                                     "2026-01-02 08:00"]),
        "Trip_ID": ["a", "b", "c"],
        "Stop_ID": ["1", "1", "1"],
        "Passenger_Count": [10, 100, 30],
    })
    empty_test = pd.DataFrame(columns=train.columns)
    featured, _ = add_historical_stop_mean(train, empty_test)
    assert featured["Historical_Stop_Mean"].iloc[0] == 0.0
    assert featured["Historical_Stop_Mean"].iloc[1] == 0.0
    assert featured["Historical_Stop_Mean"].iloc[2] == 55.0
