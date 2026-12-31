
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

from xgboost import XGBClassifier


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

RANDOM_STATE = 2026
TEST_SIZE = 0.20
VALIDATION_SIZE = 0.20

DATA_PATH = Path("data/ai4i2020.csv")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Machine failure"

CATEGORICAL_FEATURES = ["Type"]

NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


# --------------------------------------------------
# 2. Load and prepare data
# --------------------------------------------------

print("=" * 60)
print("FINAL MODEL EVALUATION - XGBOOST")
print("=" * 60)

df = pd.read_csv(DATA_PATH)
df = df.drop_duplicates().reset_index(drop=True)

X = df[FEATURES].copy()
y = df[TARGET].astype(int).copy()

print("\nDataset shape:", df.shape)
print("Feature shape:", X.shape)
print("Failure records:", int(y.sum()))
print("Non-failure records:", int((y == 0).sum()))


# --------------------------------------------------
# 3. Create development and holdout sets
# --------------------------------------------------

# The holdout is excluded from threshold selection
# and final model training.

X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)

# Split development data into training and validation.
# Validation data selects the operating threshold.

X_train, X_val, y_train, y_val = train_test_split(
    X_dev,
    y_dev,
    test_size=VALIDATION_SIZE,
    random_state=RANDOM_STATE,
    stratify=y_dev,
)

print("\nData split:")
print(f"Training records:   {len(X_train)}")
print(f"Validation records: {len(X_val)}")
print(f"Development records:{len(X_dev)}")
print(f"Holdout records:    {len(X_test)}")

print("\nFailure counts:")
print("Training:", int(y_train.sum()))
print("Validation:", int(y_val.sum()))
print("Holdout:", int(y_test.sum()))


# --------------------------------------------------
# 4. Build preprocessing and XGBoost pipeline
# --------------------------------------------------

def make_pipeline(positive_weight):
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
            (
                "num",
                StandardScaler(),
                NUMERIC_FEATURES,
            ),
        ]
    )

    classifier = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=positive_weight,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


# Handle the class imbalance using training data only.

positive_weight = (
    (y_train == 0).sum() / (y_train == 1).sum()
)

validation_model = make_pipeline(positive_weight)

print("\nTraining validation model...")
validation_model.fit(X_train, y_train)

val_probabilities = validation_model.predict_proba(
    X_val
)[:, 1]


# --------------------------------------------------
# 5. Select threshold using validation data
# --------------------------------------------------

# Select the threshold that maximizes validation F1.
# The holdout data is not used here.

thresholds = np.arange(0.20, 0.91, 0.01)

threshold_results = []

for threshold in thresholds:
    val_predictions = (
        val_probabilities >= threshold
    ).astype(int)

    precision = precision_score(
        y_val, val_predictions, zero_division=0
    )
    recall = recall_score(
        y_val, val_predictions, zero_division=0
    )
    f1 = f1_score(
        y_val, val_predictions, zero_division=0
    )

    threshold_results.append(
        {
            "Threshold": round(float(threshold), 2),
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
        }
    )

threshold_df = pd.DataFrame(threshold_results)

# If F1 ties, choose the higher threshold to favor
# fewer false alarms among the tied candidates.

best_row = threshold_df.sort_values(
    ["F1", "Threshold"],
    ascending=[False, False],
).iloc[0]

selected_threshold = float(best_row["Threshold"])

threshold_df.to_csv(
    MODEL_DIR / "final_threshold_validation.csv",
    index=False,
)

print("\nBest validation threshold:")
print(f"Threshold: {selected_threshold:.2f}")
print(f"Precision: {best_row['Precision']:.4f}")
print(f"Recall:    {best_row['Recall']:.4f}")
print(f"F1-score:  {best_row['F1']:.4f}")

print("\nTop validation thresholds:")
print(
    threshold_df.sort_values(
        ["F1", "Threshold"],
        ascending=[False, False],
    ).head(10).round(4).to_string(index=False)
)


# --------------------------------------------------
# 6. Retrain on all development data
# --------------------------------------------------

# Combine training and validation records.
# Keep the holdout completely separate.

final_positive_weight = (
    (y_dev == 0).sum() / (y_dev == 1).sum()
)

final_model = make_pipeline(final_positive_weight)

print("\nRetraining on all development data...")
final_model.fit(X_dev, y_dev)


# --------------------------------------------------
# 7. Evaluate once on the holdout
# --------------------------------------------------

print("\nEvaluating on holdout data...")

test_probabilities = final_model.predict_proba(
    X_test
)[:, 1]

test_predictions = (
    test_probabilities >= selected_threshold
).astype(int)

metrics = {
    "Model": "XGBoost",
    "Threshold": selected_threshold,
    "Accuracy": accuracy_score(y_test, test_predictions),
    "Precision": precision_score(
        y_test, test_predictions, zero_division=0
    ),
    "Recall": recall_score(
        y_test, test_predictions, zero_division=0
    ),
    "F1-score": f1_score(
        y_test, test_predictions, zero_division=0
    ),
    "ROC-AUC": roc_auc_score(
        y_test, test_probabilities
    ),
    "PR-AUC": average_precision_score(
        y_test, test_probabilities
    ),
}

cm = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1],
)

tn, fp, fn, tp = cm.ravel()

print("\n" + "=" * 60)
print("FINAL HOLDOUT RESULTS")
print("=" * 60)

for name, value in metrics.items():
    if isinstance(value, (int, float, np.integer, np.floating)):
        print(f"{name}: {value:.4f}")
    else:
        print(f"{name}: {value}")

print("\nConfusion matrix:")
print(cm)
print("\nTN:", tn)
print("FP:", fp)
print("FN:", fn)
print("TP:", tp)


# --------------------------------------------------
# 8. Save final artifacts
# --------------------------------------------------

joblib.dump(
    final_model,
    MODEL_DIR / "xgboost_final.joblib",
)

pd.DataFrame([metrics]).to_csv(
    MODEL_DIR / "final_test_metrics.csv",
    index=False,
)

pd.DataFrame(
    cm,
    index=["Actual non-failure", "Actual failure"],
    columns=["Predicted non-failure", "Predicted failure"],
).to_csv(
    MODEL_DIR / "final_confusion_matrix.csv"
)

# Save the model configuration for the API.

config = {
    "model_name": "XGBoost",
    "model_file": "xgboost_final.joblib",
    "target": TARGET,
    "features": FEATURES,
    "categorical_features": CATEGORICAL_FEATURES,
    "numeric_features": NUMERIC_FEATURES,
    "threshold": selected_threshold,
    "threshold_selection_metric": "validation F1-score",
    "random_state": RANDOM_STATE,
    "test_size": TEST_SIZE,
    "validation_size_within_development": VALIDATION_SIZE,
    "positive_class": 1,
    "negative_class": 0,
}

with open(
    MODEL_DIR / "final_model_config.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(config, file, indent=4)

print("\nSaved artifacts:")
print("- models/xgboost_final.joblib")
print("- models/final_model_config.json")
print("- models/final_test_metrics.csv")
print("- models/final_confusion_matrix.csv")
print("- models/final_threshold_validation.csv")

print("\nFinal evaluation completed.")
