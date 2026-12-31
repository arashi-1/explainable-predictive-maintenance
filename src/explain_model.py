
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

from pathlib import Path

# Load the trained XGBoost pipeline
model = joblib.load("models/xgboost.joblib")

# Load operating conditions
df = pd.read_csv("data/ai4i2020.csv")

drop_cols = [
    "UDI", "Product ID", "TWF", "HDF",
    "PWF", "OSF", "RNF", "Machine failure"
]

X = df.drop(columns=drop_cols)

# Use a manageable sample for explanations
X_sample = X.sample(n=500, random_state=42)

# Apply the exact preprocessing fitted during training
preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

X_transformed = preprocessor.transform(X_sample)
feature_names = preprocessor.get_feature_names_out()

# Create SHAP explanations
explainer = shap.TreeExplainer(classifier)
shap_values = explainer.shap_values(X_transformed)

# Handle different SHAP output formats
if isinstance(shap_values, list):
    shap_values = shap_values[1]

if getattr(shap_values, "ndim", 0) == 3:
    shap_values = shap_values[:, :, 1]

# Global feature importance
plt.figure()
shap.summary_plot(
    shap_values,
    X_transformed,
    feature_names=feature_names,
    plot_type="bar",
    show=False,
)
plt.title("Global Feature Importance - XGBoost")
plt.tight_layout()
plt.savefig("models/shap_feature_importance.png", dpi=200,
            bbox_inches="tight")
plt.show()

# Feature impact distribution
shap.summary_plot(
    shap_values,
    X_transformed,
    feature_names=feature_names,
    show=False,
)
plt.title("SHAP Impact on Machine Failure Predictions")
plt.savefig("models/shap_summary.png", dpi=200,
            bbox_inches="tight")
plt.show()

print("SHAP analysis completed.")
print("Saved plots:")
print("- models/shap_feature_importance.png")
print("- models/shap_summary.png")
