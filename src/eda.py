
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Load dataset
DATA_PATH = Path("data/ai4i2020.csv")
df = pd.read_csv(DATA_PATH)

# 1. Basic dataset information
print("\n--- First 5 records ---")
print(df.head())

print("\n--- Dataset shape ---")
print(df.shape)

print("\n--- Column names ---")
print(df.columns.tolist())

print("\n--- Data types and missing values ---")
df.info()
print(df.isnull().sum())

# 2. Duplicate records
print("\n--- Duplicate rows ---")
print(df.duplicated().sum())

# 3. Failure distribution
target = "Machine failure"

print("\n--- Machine failure distribution ---")
print(df[target].value_counts())
print("\nFailure percentages:")
print((df[target].value_counts(normalize=True) * 100).round(2))

# 4. Plot target distribution
sns.countplot(data=df, x=target)
plt.title("Machine Failure Distribution")
plt.xlabel("Machine failure (0 = No, 1 = Yes)")
plt.ylabel("Number of records")
plt.tight_layout()
plt.show()

# 5. Operating-condition distributions
features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

df[features].hist(figsize=(12, 8), bins=30)
plt.suptitle("Machine Operating Conditions")
plt.tight_layout()
plt.show()

# 6. Compare feature values by failure status
print("\n--- Mean operating conditions by failure status ---")
print(df.groupby(target)[features].mean().round(2))

# 7. Correlation heatmap for numeric columns
numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(12, 8))
sns.heatmap(
    numeric_df.corr(),
    cmap="coolwarm",
    center=0
)
plt.title("Numeric Feature Correlation Heatmap")
plt.tight_layout()
plt.show()