import { useState } from "react";

const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

const initialValues = {
  Type: "M",
  "Air temperature [K]": 300,
  "Process temperature [K]": 310,
  "Rotational speed [rpm]": 1500,
  "Torque [Nm]": 40,
  "Tool wear [min]": 120,
};

const fields = [
  { key: "Type", label: "Machine type", unit: "", type: "select" },
  {
    key: "Air temperature [K]",
    label: "Air temperature",
    unit: "K",
    type: "number",
    min: 250,
    max: 350,
  },
  {
    key: "Process temperature [K]",
    label: "Process temperature",
    unit: "K",
    type: "number",
    min: 250,
    max: 400,
  },
  {
    key: "Rotational speed [rpm]",
    label: "Rotational speed",
    unit: "RPM",
    type: "number",
    min: 1,
    max: 10000,
  },
  {
    key: "Torque [Nm]",
    label: "Torque",
    unit: "Nm",
    type: "number",
    min: 0,
    max: 500,
  },
  {
    key: "Tool wear [min]",
    label: "Tool wear",
    unit: "min",
    type: "number",
    min: 0,
    max: 1000,
  },
];

const performanceMetrics = [
  { label: "Accuracy", value: "98.50%", note: "Overall correct predictions" },
  {
    label: "Precision",
    value: "77.94%",
    note: "Predicted failures that were actual failures",
  },
  { label: "Recall", value: "77.94%", note: "Actual failures detected" },
  {
    label: "F1-score",
    value: "77.94%",
    note: "Balance of precision and recall",
  },
  { label: "ROC-AUC", value: "98.71%", note: "Overall discrimination ability" },
  { label: "PR-AUC", value: "83.45%", note: "Precision-recall performance" },
];

function MetricCard({ label, value, note, color }) {
  return (
    <div className="metric-card">
      <p className="muted">{label}</p>
      <h2 style={{ color }}>{value}</h2>
      <p className="metric-note">{note}</p>
    </div>
  );
}

function App() {
  const [values, setValues] = useState(initialValues);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  function updateField(key, value) {
    setValues((previous) => ({ ...previous, [key]: value }));
  }

  async function handleSubmit(event) {
    event.preventDefault();
    setLoading(true);
    setError("");
    setResult(null);

    const payload = {
      Type: values.Type,
      "Air temperature [K]": Number(values["Air temperature [K]"]),
      "Process temperature [K]": Number(values["Process temperature [K]"]),
      "Rotational speed [rpm]": Number(values["Rotational speed [rpm]"]),
      "Torque [Nm]": Number(values["Torque [Nm]"]),
      "Tool wear [min]": Number(values["Tool wear [min]"]),
    };

    try {
      const response = await fetch(`${API_URL}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Prediction request failed.");
      }

      setResult(data);
    } catch (err) {
      setError(
        err.message === "Failed to fetch"
          ? `Cannot reach the API at ${API_URL}. Please check that the backend is running.`
          : err.message,
      );
    } finally {
      setLoading(false);
    }
  }

  const score = result ? result.failure_probability * 100 : null;

  const riskColor = result
    ? result.risk_category === "High"
      ? "#f87171"
      : result.risk_category === "Medium"
        ? "#fbbf24"
        : "#34d399"
    : "#60a5fa";

  const maxContribution = result
    ? Math.max(
        ...result.explanations.map((item) => Math.abs(item.shap_value)),
        0.01,
      )
    : 1;

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="#">
          <span className="brand-icon">✳</span>
          <span>
            <strong>
              MAINTAIN<span className="brand-accent">IQ</span>
            </strong>
            <small>INTELLIGENT OPERATIONS</small>
          </span>
        </a>

        <div className="system-status">
          <span className="status-dot" />
          ML DASHBOARD
        </div>
      </header>

      <section className="page-heading">
        <div>
          <p className="eyebrow">INDUSTRIAL ANALYTICS / OVERVIEW</p>
          <h1>
            Predictive maintenance<span>.</span>
          </h1>
          <p className="subtitle">
            Anticipate equipment failures with machine learning and explainable
            AI.
          </p>
        </div>
        <div className="model-badge">
          <span className="status-dot" />
          XGBoost · SHAP
        </div>
      </section>

      <section className="metrics-grid">
        <MetricCard
          label="MODEL"
          value="XGBoost"
          note="Supervised classification"
          color="#e5e7eb"
        />
        <MetricCard
          label="TEST ROC-AUC"
          value="98.71%"
          note="Previously evaluated holdout"
          color="#60a5fa"
        />
        <MetricCard
          label="DECISION THRESHOLD"
          value="80%"
          note="Selected using validation data"
          color="#c4b5fd"
        />
        <MetricCard
          label="CURRENT ASSESSMENT"
          value={result ? result.risk_category : "Awaiting input"}
          note={result ? result.prediction : "Submit machine parameters"}
          color={riskColor}
        />
      </section>

      <section className="workspace">
        <div className="panel input-panel">
          <div className="panel-heading">
            <div>
              <p className="eyebrow">01 / INPUT PARAMETERS</p>
              <h2>Machine configuration</h2>
            </div>
            <span className="step-icon">01</span>
          </div>

          <p className="panel-description">
            Enter the operating conditions to estimate failure risk.
          </p>

          <form onSubmit={handleSubmit}>
            <div className="form-grid">
              {fields.map((field) => (
                <label className="field" key={field.key}>
                  <span className="field-label">{field.label}</span>

                  {field.type === "select" ? (
                    <select
                      value={values[field.key]}
                      onChange={(event) =>
                        updateField(field.key, event.target.value)
                      }
                    >
                      <option value="L">L — Low quality</option>
                      <option value="M">M — Medium quality</option>
                      <option value="H">H — High quality</option>
                    </select>
                  ) : (
                    <div className="input-wrap">
                      <input
                        type="number"
                        required
                        min={field.min}
                        max={field.max}
                        step="any"
                        value={values[field.key]}
                        onChange={(event) =>
                          updateField(field.key, event.target.value)
                        }
                      />
                      <span>{field.unit}</span>
                    </div>
                  )}
                </label>
              ))}
            </div>

            <p className="form-hint">
              Values must fall within the API's configured validation limits.
            </p>

            <button className="primary-button" type="submit" disabled={loading}>
              {loading ? "Analyzing machine..." : "Run failure analysis"}
              {!loading && <span>↗</span>}
            </button>
          </form>

          {error && <div className="error-message">{error}</div>}
        </div>

        <div className="right-column">
          <section className="panel result-panel">
            <div className="panel-heading">
              <div>
                <p className="eyebrow">02 / MODEL OUTPUT</p>
                <h2>Failure assessment</h2>
              </div>
              <span className="result-symbol">◎</span>
            </div>

            {result ? (
              <>
                <div className="score-row">
                  <div>
                    <p className="muted">Estimated failure-class score</p>
                    <div className="score-value">
                      {score.toFixed(4)}
                      <span>%</span>
                    </div>
                  </div>
                  <span
                    className="risk-pill"
                    style={{ color: riskColor, borderColor: riskColor }}
                  >
                    {result.risk_category} risk
                  </span>
                </div>

                <div className="progress-track">
                  <div
                    className="progress-fill"
                    style={{
                      width: `${Math.min(score, 100)}%`,
                      background: riskColor,
                    }}
                  />
                </div>

                <div className="threshold-row">
                  <span>Score: {score.toFixed(4)}%</span>
                  <span>Threshold: {(result.threshold * 100).toFixed(0)}%</span>
                </div>

                <div className="prediction-box">
                  <span className="prediction-icon">
                    {result.prediction === "Failure risk" ? "!" : "✓"}
                  </span>
                  <div>
                    <strong>{result.prediction}</strong>
                    <p>
                      {result.prediction === "Failure risk"
                        ? "The model score meets or exceeds the decision threshold."
                        : "The model score is below the decision threshold."}
                    </p>
                  </div>
                </div>
              </>
            ) : (
              <div className="empty-state">
                <div className="empty-icon">⌁</div>
                <h3>No assessment yet</h3>
                <p>Submit machine parameters to see the model's prediction.</p>
              </div>
            )}
          </section>

          <section className="panel explanation-panel">
            <div className="panel-heading">
              <div>
                <p className="eyebrow">03 / EXPLAINABLE AI</p>
                <h2>Feature contributions</h2>
              </div>
              <span className="result-symbol">⌘</span>
            </div>

            <p className="panel-description">
              SHAP contributions to the model's raw output, ranked by magnitude.
            </p>

            {result ? (
              <div className="contribution-list">
                {result.explanations.map((item, index) => {
                  const positive = item.shap_value > 0;
                  const width = Math.max(
                    (Math.abs(item.shap_value) / maxContribution) * 100,
                    1,
                  );

                  return (
                    <div
                      className="contribution-item"
                      key={`${item.feature}-${index}`}
                    >
                      <div className="contribution-top">
                        <span>{item.feature}</span>
                        <strong className={positive ? "positive" : "negative"}>
                          {item.shap_value > 0 ? "+" : ""}
                          {item.shap_value.toFixed(4)}
                        </strong>
                      </div>

                      <div className="contribution-track">
                        <div
                          className={`contribution-bar ${
                            positive ? "bar-positive" : "bar-negative"
                          }`}
                          style={{ width: `${width}%` }}
                        />
                      </div>

                      <div className="contribution-bottom">
                        <span>Input: {item.value}</span>
                        <span>
                          {positive
                            ? "Raises raw output"
                            : item.shap_value < 0
                              ? "Lowers raw output"
                              : "No contribution"}
                        </span>
                      </div>
                    </div>
                  );
                })}
              </div>
            ) : (
              <div className="empty-state compact">
                <p>Feature explanations will appear after analysis.</p>
              </div>
            )}
          </section>
        </div>
      </section>

      {/* NEW: Model performance section */}
      <section className="panel performance-panel">
        <div className="panel-heading">
          <div>
            <p className="eyebrow">04 / MODEL PERFORMANCE</p>
            <h2>Evaluation results</h2>
          </div>
          <span className="result-symbol">↗</span>
        </div>

        <p className="panel-description">
          XGBoost evaluation on the 2,000-sample holdout set, using the decision
          threshold selected on validation data.
        </p>

        <div className="performance-grid">
          {performanceMetrics.map((metric) => (
            <div className="performance-card" key={metric.label}>
              <p className="muted">{metric.label}</p>
              <h3>{metric.value}</h3>
              <p className="metric-note">{metric.note}</p>
            </div>
          ))}
        </div>

        <div className="confusion-section">
          <div className="confusion-heading">
            <div>
              <h3>Confusion matrix</h3>
              <p className="muted">
                Actual outcomes compared with model predictions
              </p>
            </div>
            <span className="sample-count">2,000 TEST SAMPLES</span>
          </div>

          <div className="confusion-table-wrap">
            <table className="confusion-table">
              <thead>
                <tr>
                  <th>Actual / Predicted</th>
                  <th>Non-failure</th>
                  <th>Failure</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <th>Non-failure</th>
                  <td className="matrix-correct">
                    <strong>1,917</strong>
                    <span>True negatives</span>
                  </td>
                  <td className="matrix-error">
                    <strong>15</strong>
                    <span>False positives</span>
                  </td>
                </tr>
                <tr>
                  <th>Failure</th>
                  <td className="matrix-error">
                    <strong>15</strong>
                    <span>False negatives</span>
                  </td>
                  <td className="matrix-correct">
                    <strong>53</strong>
                    <span>True positives</span>
                  </td>
                </tr>
              </tbody>
            </table>
          </div>

          <div className="confusion-insights">
            <div>
              <span className="insight-number">53 / 68</span>
              <p>Actual failures detected</p>
            </div>
            <div>
              <span className="insight-number">15</span>
              <p>Failures missed by the model</p>
            </div>
            <div>
              <span className="insight-number">15</span>
              <p>False alarms</p>
            </div>
          </div>
        </div>

        <p className="performance-note">
          <strong>Interpretation:</strong> The model correctly classified 1,970
          of 2,000 samples. It detected 53 of 68 actual failures and missed 15.
          These are offline test results; real-world performance may differ. The
          model's output score is not necessarily a calibrated real-world
          failure probability.
        </p>
      </section>

      <footer className="footer">
        <span>MAINTAINIQ · EXPLAINABLE PREDICTIVE MAINTENANCE</span>
        <span>RESEARCH PROTOTYPE · NOT A SAFETY CERTIFICATION</span>
      </footer>

      {result && <p className="disclaimer">{result.message}</p>}
    </main>
  );
}

export default App;
