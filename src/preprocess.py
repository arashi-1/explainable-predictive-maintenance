
import pandas as pd
from pathlib import Path

# Load dataset
DATA_PATH = Path("data/ai4i2020.csv")
df = pd.read_csv(DATA_PATH)

print("Original dataset shape:", df.shape)

# Remove duplicate records, if any
df = df.drop_duplicates()

# Remove identifiers and failure-mode indicators
columns_to_drop = [
    "UDI",
    "Product ID",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]

X = df.drop(columns=columns_to_drop + ["Machine failure"])
y = df["Machine failure"]

print("\nFeatures:")
print(X.columns.tolist())

print("\nTarget distribution:")
print(y.value_counts())
print((y.value_counts(normalize=True) * 100).round(2))

print("\nFeature shape:", X.shape)
print("Target shape:", y.shape)

# Save prepared features and target for inspection
output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

prepared = X.copy()
prepared["Machine failure"] = y
prepared.to_csv(output_dir / "prepared_data.csv", index=False)

print("\nPrepared dataset saved to data/processed/prepared_data.csv")
