import { useEffect, useState } from "react";
import "./App.css";

const API = "http://127.0.0.1:8000";

function App() {
  const [summary, setSummary] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [uncertainty, setUncertainty] = useState(null);
  const [maintenance, setMaintenance] = useState(null);
  const [shap, setShap] = useState([]);
  const [sampleIndex, setSampleIndex] = useState(0);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    loadDashboard();
  }, []);

  async function loadDashboard() {
    try {
      const [
        summaryRes,
        uncertaintyRes,
        maintenanceRes,
        shapRes,
      ] = await Promise.all([
        fetch(`${API}/summary`),
        fetch(`${API}/uncertainty`),
        fetch(`${API}/maintenance`),
        fetch(`${API}/shap`),
      ]);

      setSummary(await summaryRes.json());
      setUncertainty(await uncertaintyRes.json());
      setMaintenance(await maintenanceRes.json());
      setShap(await shapRes.json());

      getPrediction(0);
    } catch (error) {
      console.error("API error:", error);
    }
  }

  async function getPrediction(index = sampleIndex) {
    setLoading(true);

    try {
      const response = await fetch(`${API}/predict`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          sample_index: Number(index),
        }),
      });

      const data = await response.json();
      setPrediction(data);
    } catch (error) {
      console.error("Prediction error:", error);
    }

    setLoading(false);
  }

  return (
    <div className="dashboard">

      <header className="header">
        <div>
          <h1>Predictive Maintenance</h1>
          <p>IEEE PHM 2012 • Hybrid Transformer-BiLSTM</p>
        </div>

        <div className="status">
          <span className="status-dot"></span>
          API Connected
        </div>
      </header>

      <main>

        {/* SUMMARY CARDS */}

        <section className="cards">

          <div className="card">
            <h3>Test Samples</h3>
            <div className="value">
              {summary?.test_samples ?? "-"}
            </div>
          </div>

          <div className="card">
            <h3>Input Sequence</h3>
            <div className="value">
              {summary
                ? `${summary.input_shape[1]} × ${summary.input_shape[2]}`
                : "-"}
            </div>
          </div>

          <div className="card">
            <h3>SHAP Features</h3>
            <div className="value">
              {summary?.shap_features ?? "-"}
            </div>
          </div>

          <div className="card">
            <h3>Uncertainty Samples</h3>
            <div className="value">
              {summary?.uncertainty_samples ?? "-"}
            </div>
          </div>

        </section>

        {/* PREDICTION */}

        <section className="panel">

          <div className="panel-title">
            <h2>RUL Prediction</h2>
            <span>Remaining Useful Life</span>
          </div>

          <div className="prediction-controls">

            <label>
              Test Sample Index
            </label>

            <input
              type="number"
              min="0"
              max={(summary?.test_samples ?? 1) - 1}
              value={sampleIndex}
              onChange={(e) =>
                setSampleIndex(e.target.value)
              }
            />

            <button
              onClick={() => getPrediction(sampleIndex)}
              disabled={loading}
            >
              {loading ? "Predicting..." : "Predict RUL"}
            </button>

          </div>

          {prediction && (
            <div className="prediction-grid">

              <div>
                <span>Actual RUL</span>
                <strong>{prediction.actual_rul.toFixed(2)}</strong>
              </div>

              <div>
                <span>Predicted RUL</span>
                <strong>
                  {prediction.predicted_rul.toFixed(2)}
                </strong>
              </div>

              <div>
                <span>Absolute Error</span>
                <strong>
                  {prediction.absolute_error.toFixed(2)}
                </strong>
              </div>

            </div>
          )}

        </section>

        {/* UNCERTAINTY + MAINTENANCE */}

        <section className="two-column">

          <div className="panel">

            <div className="panel-title">
              <h2>Prediction Uncertainty</h2>
            </div>

            {uncertainty && (
              <div className="metrics">

                <div className="metric">
                  <span>Prediction Std</span>
                  <strong>
                    {uncertainty.prediction_std.toFixed(2)}
                  </strong>
                </div>

                <div className="metric">
                  <span>95% Lower CI</span>
                  <strong>
                    {uncertainty.lower_95_ci.toFixed(2)}
                  </strong>
                </div>

                <div className="metric">
                  <span>95% Upper CI</span>
                  <strong>
                    {uncertainty.upper_95_ci.toFixed(2)}
                  </strong>
                </div>

                <div className="metric">
                  <span>Confidence</span>
                  <strong>
                    {uncertainty.confidence_percentage.toFixed(2)}%
                  </strong>
                </div>

                <div className="level">
                  Uncertainty:{" "}
                  <b>{uncertainty.uncertainty_level}</b>
                </div>

              </div>
            )}

          </div>

          <div className="panel">

            <div className="panel-title">
              <h2>Maintenance Decision</h2>
            </div>

            {maintenance && (
              <>
                <div className="risk">
                  <span>Risk Level</span>
                  <strong>
                    {maintenance.Risk_Level}
                  </strong>
                </div>

                <div className="maintenance-info">

                  <p>
                    <b>Predicted RUL:</b>{" "}
                    {maintenance.Predicted_RUL.toFixed(2)}
                  </p>

                  <p>
                    <b>Uncertainty:</b>{" "}
                    {maintenance.Prediction_Uncertainty.toFixed(2)}
                  </p>

                  <p>
                    <b>Uncertainty Level:</b>{" "}
                    {maintenance.Uncertainty_Level}
                  </p>

                </div>
              </>
            )}

          </div>

        </section>

        {/* SHAP */}

        <section className="panel">

          <div className="panel-title">
            <h2>Top SHAP Features</h2>
            <span>Feature Importance</span>
          </div>

          <div className="shap-list">

            {shap.slice(0, 10).map((item, index) => {

              const max =
                shap[0]?.mean_abs_shap || 1;

              const width =
                (item.mean_abs_shap / max) * 100;

              return (
                <div className="shap-row" key={item.feature}>

                  <div className="feature-name">
                    {index + 1}. {item.feature}
                  </div>

                  <div className="bar-container">
                    <div
                      className="bar"
                      style={{ width: `${width}%` }}
                    ></div>
                  </div>

                  <div className="shap-value">
                    {item.mean_abs_shap.toFixed(6)}
                  </div>

                </div>
              );
            })}

          </div>

        </section>

        {/* RECOMMENDATIONS */}

        <section className="panel">

          <div className="panel-title">
            <h2>Condition-Based Recommendations</h2>
          </div>

          {maintenance?.Recommendations && (
            <div className="recommendations">

              {maintenance.Recommendations
                .split(" | ")
                .map((recommendation, index) => (

                  <div
                    className="recommendation"
                    key={index}
                  >
                    <span>{index + 1}</span>
                    <p>{recommendation}</p>
                  </div>

                ))}

            </div>
          )}

        </section>

      </main>

      <footer>
        Predictive Maintenance • IEEE PHM 2012
      </footer>

    </div>
  );
}

export default App;