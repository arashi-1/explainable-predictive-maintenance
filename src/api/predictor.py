
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from src.api.schemas import MachineInput


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "xgboost_final.joblib"
CONFIG_PATH = MODEL_DIR / "final_model_config.json"

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Final model not found: {MODEL_PATH}")

if not CONFIG_PATH.exists():
    raise FileNotFoundError(
        f"Model configuration not found: {CONFIG_PATH}"
    )

model = joblib.load(MODEL_PATH)

with open(CONFIG_PATH, "r", encoding="utf-8") as file:
    config = json.load(file)

THRESHOLD = float(config["threshold"])
FEATURES = config["features"]

classifier = model.named_steps["classifier"]
preprocessor = model.named_steps["preprocessor"]

explainer = shap.TreeExplainer(classifier)


def prepare_input(machine: MachineInput) -> pd.DataFrame:
    """Create a DataFrame using the original training feature names."""

    row = {
        "Type": machine.machine_type,
        "Air temperature [K]": machine.air_temperature,
        "Process temperature [K]": machine.process_temperature,
        "Rotational speed [rpm]": machine.rotational_speed,
        "Torque [Nm]": machine.torque,
        "Tool wear [min]": machine.tool_wear,
    }

    return pd.DataFrame([row], columns=FEATURES)


def get_shap_values(transformed_input):
    """Return SHAP contributions for the failure class."""

    shap_output = explainer.shap_values(transformed_input)

    if isinstance(shap_output, list):
        shap_output = shap_output[1]

    shap_output = np.asarray(shap_output)

    # Handle SHAP output shapes that include a class dimension.
    if shap_output.ndim == 3:
        shap_output = shap_output[0, :, 1]
    elif shap_output.ndim == 2:
        shap_output = shap_output[0]

    return shap_output


def predict_machine(machine: MachineInput) -> dict:
    input_df = prepare_input(machine)

    # Model score and threshold-based prediction.
    failure_score = float(model.predict_proba(input_df)[0, 1])

    prediction = (
        "Failure risk"
        if failure_score >= THRESHOLD
        else "No failure predicted"
    )

    # Provisional score bands for dashboard display.
    if failure_score < 0.30:
        risk_category = "Low"
    elif failure_score < 0.70:
        risk_category = "Medium"
    else:
        risk_category = "High"

    # Transform the input exactly as the trained model expects.
    transformed_input = preprocessor.transform(input_df)

    feature_names = preprocessor.get_feature_names_out()
    shap_values = get_shap_values(transformed_input)

    # Keep original, human-readable values for explanations.
    original_values = {
        "Type": machine.machine_type,
        "Air temperature [K]": machine.air_temperature,
        "Process temperature [K]": machine.process_temperature,
        "Rotational speed [rpm]": machine.rotational_speed,
        "Torque [Nm]": machine.torque,
        "Tool wear [min]": machine.tool_wear,
    }

    explanations = []

    for name, shap_value in zip(feature_names, shap_values):
        name = str(name)

        if name.startswith("cat__Type_"):
            category = name.replace("cat__Type_", "")
            feature_name = name.replace("cat__", "")
            original_value = int(machine.machine_type == category)

        elif name.startswith("num__"):
            feature_name = name.replace("num__", "")
            original_value = original_values[feature_name]

        else:
            feature_name = name
            original_value = original_values.get(name, "N/A")

        shap_value = float(shap_value)

        explanations.append({
            "feature": feature_name,
            "value": original_value,
            "shap_value": shap_value,
            "direction": (
                "increases_failure_score"
                if shap_value > 0
                else "decreases_failure_score"
                if shap_value < 0
                else "no_contribution"
            ),
        })

    # Show the strongest contributions first.
    explanations.sort(
        key=lambda item: abs(item["shap_value"]),
        reverse=True,
    )

    return {
        "failure_probability": round(failure_score, 6),
        "threshold": THRESHOLD,
        "prediction": prediction,
        "risk_category": risk_category,
        "explanations": explanations,
        "message": (
            "The failure score is the model's estimated output and is not "
            "necessarily a calibrated real-world probability. SHAP "
            "contributions explain the model's raw output (typically "
            "log-odds), not direct probability changes or physical causation."
        ),
    }
