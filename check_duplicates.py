
import pandas as pd

file_path = "data/FINAL_CLEANED_ENCODED_DATASET.xlsx"

df = pd.read_excel(file_path)

print("Dataset shape:", df.shape)
print("Exact duplicate rows:", df.duplicated().sum())

# Identify duplicate records for the same trip,
# stop, date and scheduled time.
key_columns = [
    "Trip_ID",
    "Stop_ID",
    "Date",
    "Scheduled_Time"
]

duplicate_count = df.duplicated(
    subset=key_columns
).sum()

print("\nDuplicate trip-stop-time combinations:", duplicate_count)

duplicates = df[
    df.duplicated(subset=key_columns, keep=False)
]

if duplicates.empty:
    print("\nNo duplicate trip-stop-time combinations found.")
else:
    print("\nDuplicate records:")
    print(
        duplicates.sort_values(key_columns)
        .to_string(index=False)
    )

