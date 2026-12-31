Explainable Machine Learning-Based Predictive Maintenance System
A research prototype that predicts machine failure from operational readings using XGBoost, exposes predictions through FastAPI, and provides instance-level explanations using SHAP in a React web interface.
Stack

- Python, pandas, NumPy, scikit-learn, XGBoost, SHAP, joblib
- FastAPI, Uvicorn, Pydantic
- React, Vite, Tailwind CSS v4
- Dataset: AI4I 2020 Predictive Maintenance dataset

Features used

- Type
- Air temperature [K]
- Process temperature [K]
- Rotational speed [rpm]
- Torque [Nm]
- Tool wear [min]
  The target is Machine failure. UDI/Product ID and failure-mode indicator columns (TWF, HDF, PWF, OSF, RNF) are excluded to reduce leakage.

Reported holdout results
Threshold: 0.80
Metric Result
Accuracy 98.50%
Precision 77.94%
Recall 77.94%
F1-score 77.94%
ROC-AUC 98.71%
PR-AUC 83.45%
Confusion matrix (actual rows: non-failure, failure; predicted columns: non-failure, failure):
[[1917, 15],
 [15, 53]]
The dataset contains 10,000 records: 339 failures and 9,661 non-failures. Because failures are relatively rare, do not interpret accuracy alone as evidence of performance.

Run locally

Backend

From the repository root in PowerShell:
.venv\Scripts\Activate.ps1
python -m uvicorn src.api.main:app --reload
API: http://127.0.0.1:8000
Swagger docs: http://127.0.0.1:8000/docs

Frontend

In a second terminal:
cd frontend
npm install
npm run dev
Open the URL printed by Vite, usually http://localhost:5173.

API

- GET / — basic API response
- GET /health — basic model-file availability check
- POST /predict — returns prediction and SHAP explanations
- GET /docs — interactive API documentation
  Example POST /predict body:
  {
  "Air temperature [K]": 300,
  "Process temperature [K]": 310,
  "Rotational speed [rpm]": 1500,
  "Tool wear [min]": 120,
  "Torque [Nm]": 40,
  "Type": "M"
  }
  Invalid input can return HTTP 422. The frontend reports a connection error if the API is unavailable.

Important limitations

- This is a benchmark-data research prototype, not a certified industrial safety system.
- Model scores are not necessarily calibrated real-world probabilities.
- SHAP explains model contributions; it does not prove causality.
- Application risk bands should be treated as provisional unless calibrated and validated.
- Earlier model-comparison work used a test split during development. Therefore, describe the current holdout results transparently and do not claim that the holdout was never involved in model selection.
- Validate on representative real machine data before operational use.

Verification performed

- Repeated final evaluation matched the previous metrics, threshold, and confusion matrix.
- Frontend/API prediction consistency checked.
- Invalid input rejected with HTTP 422.
- SHAP contributions reconstructed the model raw output within numerical tolerance for a tested instance.
- Backend-offline error and recovery checked.
- Dashboard metrics matched saved evaluation artifacts.
