
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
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

# Load original dataset
df = pd.read_csv("data/ai4i2020.csv")

# Remove identifiers and failure-mode columns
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

# Split once so all algorithms use identical records
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

def make_preprocessor():
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("num", StandardScaler(), numeric),
    ])

# Handle rare failures during training
positive_weight = (y_train == 0).sum() / (y_train == 1).sum()

models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced", max_iter=2000
    ),
    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced", random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ),
    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=positive_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    ),
}

results = []
output_dir = Path("models")
output_dir.mkdir(exist_ok=True)

for name, classifier in models.items():
    pipeline = Pipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", classifier),
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, probabilities),
        "PR-AUC": average_precision_score(y_test, probabilities),
    }
    results.append(metrics)

    print(f"\n--- {name} ---")
    for metric, value in metrics.items():
        if metric != "Model":
            print(f"{metric}: {value:.4f}")

    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))

    filename = name.lower().replace(" ", "_") + ".joblib"
    joblib.dump(pipeline, output_dir / filename)

# Save comparison results
comparison = pd.DataFrame(results)
comparison.to_csv("models/model_comparison.csv", index=False)

print("\n--- MODEL COMPARISON ---")
print(
    comparison.round(4).sort_values(
        "PR-AUC", ascending=False
    ).to_string(index=False)
)
print("\nSaved comparison to models/model_comparison.csv")
