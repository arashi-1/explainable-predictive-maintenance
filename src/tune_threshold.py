
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
)
from xgboost import XGBClassifier

df = pd.read_csv("data/ai4i2020.csv")

drop_cols = [
    "UDI", "Product ID", "TWF", "HDF",
    "PWF", "OSF", "RNF", "Machine failure"
]
X = df.drop(columns=drop_cols)
y = df["Machine failure"]

categorical = ["Type"]
numeric = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

# First reserve the final test set
X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# Split development data into training and validation sets
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev, test_size=0.20,
    stratify=y_dev, random_state=42
)

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ("num", StandardScaler(), numeric),
])

positive_weight = (y_train == 0).sum() / (y_train == 1).sum()

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=positive_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )),
])

model.fit(X_train, y_train)
probabilities = model.predict_proba(X_val)[:, 1]

print("Validation records:", len(X_val))
print("Validation failures:", int(y_val.sum()))
print(
    "Validation PR-AUC:",
    round(average_precision_score(y_val, probabilities), 4)
)

print("\nThreshold | Precision | Recall | F1")
for threshold in [0.20, 0.30, 0.40, 0.50, 0.60, 0.70]:
    predictions = (probabilities >= threshold).astype(int)

    precision = precision_score(
        y_val, predictions, zero_division=0
    )
    recall = recall_score(
        y_val, predictions, zero_division=0
    )
    f1 = f1_score(y_val, predictions, zero_division=0)

    print(
        f"{threshold:9.2f} | {precision:9.3f} | "
        f"{recall:6.3f} | {f1:.3f}"
    )

print("\nThreshold evaluation complete.")
print("The final test set has not been used.")
