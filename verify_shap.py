
import numpy as np
import shap

from src.api.predictor import (
    model,
    preprocessor,
    classifier,
    prepare_input,
)
from src.api.schemas import MachineInput

machine = MachineInput(
    **{
        "Type": "M",
        "Air temperature [K]": 300,
        "Process temperature [K]": 310,
        "Rotational speed [rpm]": 1500,
        "Torque [Nm]": 40,
        "Tool wear [min]": 120,
    }
)

input_df = prepare_input(machine)
transformed = preprocessor.transform(input_df)

explainer = shap.TreeExplainer(classifier)
explanation = explainer(transformed)

shap_values = np.asarray(explanation.values)
base_values = np.asarray(explanation.base_values)

# Handle binary-class SHAP output dimensions.
if shap_values.ndim == 3:
    values = shap_values[0, :, 1]
    base = float(base_values.reshape(-1)[1])
else:
    values = shap_values.reshape(-1)
    base = float(base_values.reshape(-1)[0])

shap_raw_output = base + float(np.sum(values))
model_raw_output = float(
    classifier.predict(transformed, output_margin=True)[0]
)

print("SHAP base value:", base)
print("Sum of SHAP values:", float(np.sum(values)))
print("SHAP reconstructed raw output:", shap_raw_output)
print("Model raw output:", model_raw_output)
print("Absolute difference:", abs(shap_raw_output - model_raw_output))

if np.isclose(shap_raw_output, model_raw_output, atol=1e-4):
    print("\nPASS: SHAP values reconstruct the model raw output.")
else:
    print("\nCHECK REQUIRED: SHAP and model outputs do not match.")
