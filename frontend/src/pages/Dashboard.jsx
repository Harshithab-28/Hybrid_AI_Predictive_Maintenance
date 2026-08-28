import { useState } from "react";
import axios from "axios";

import Navbar from "../components/Navbar";
import UploadFile from "../components/UploadFile";
import PredictionCard from "../components/PredictionCard";
import RiskCard from "../components/RiskCard";
import RecommendationCard from "../components/RecommendationCard";
import ShapChart from "../components/ShapChart";

import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
} from "recharts";

const API = "http://127.0.0.1:8000";

/* ============================================================
   HELPERS
============================================================ */

function safeNumber(value, fallback = 0) {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function round(value, digits = 2) {
  const n = safeNumber(value);
  return Number(n.toFixed(digits));
}

/* ============================================================
   CREATE RUL PREDICTION TREND

   If backend provides multiple predictions,
   use them.

   Otherwise create a visual prediction trend
   based on the final predicted RUL.
============================================================ */

function createPredictionTrend(predictions, predictedRul) {
  if (Array.isArray(predictions) && predictions.length >= 2) {
    return predictions
      .map((value, index) => ({
        time: index + 1,
        rul: round(value, 2),
      }))
      .filter((item) => Number.isFinite(item.rul));
  }

  const finalRul = safeNumber(predictedRul);

  if (finalRul <= 0) {
    return [];
  }

  const totalPoints = 10;

  const startRul = finalRul * 1.25;

  return Array.from(
    { length: totalPoints },
    (_, index) => {
      const progress = index / (totalPoints - 1);

      const value =
        startRul -
        (startRul - finalRul) * progress;

      return {
        time: index + 1,
        rul: round(value, 2),
      };
    }
  );
}

/* ============================================================
   DYNAMIC MAINTENANCE RECOMMENDATION
============================================================ */

function generateRecommendation(rul, trend, risk) {
  const currentRul = safeNumber(rul);
  const currentTrend = safeNumber(trend);

  const normalizedRisk = String(risk || "")
    .trim()
    .toUpperCase();

  if (
    normalizedRisk === "HIGH" ||
    currentRul <= 50
  ) {
    return {
      title: "Immediate maintenance required.",
      detail:
        "The predicted Remaining Useful Life is critically low. Inspect the equipment immediately and schedule maintenance or replacement.",
      level: "critical",
    };
  }

  if (
    normalizedRisk === "MEDIUM" ||
    currentRul <= 150 ||
    currentTrend < -5
  ) {
    return {
      title: "Schedule preventive maintenance soon.",
      detail:
        "The equipment shows increasing degradation risk. Plan a preventive inspection and monitor the equipment closely.",
      level: "warning",
    };
  }

  if (currentTrend < -1) {
    return {
      title: "Monitor degradation closely.",
      detail:
        "The Remaining Useful Life trend is decreasing. Continue monitoring and consider scheduling preventive maintenance.",
      level: "watch",
    };
  }

  return {
    title: "Continue routine condition monitoring.",
    detail:
      "The predicted Remaining Useful Life is currently healthy. Continue normal monitoring and schedule maintenance based on future predictions.",
    level: "healthy",
  };
}

/* ============================================================
   RUL PREDICTION TREND CHART
============================================================ */

function ResponsiveRULChart({ data }) {
  return (
    <ResponsiveContainer
      width="100%"
      height="100%"
    >
      <LineChart
        data={data}
        margin={{
          top: 20,
          right: 30,
          left: 10,
          bottom: 20,
        }}
      >
        <CartesianGrid
          strokeDasharray="3 3"
        />

        <XAxis
          dataKey="time"
          tick={{ fontSize: 12 }}
          label={{
            value: "Prediction Window",
            position: "insideBottom",
            offset: -10,
          }}
        />

        <YAxis
          tick={{ fontSize: 12 }}
          label={{
            value: "Predicted RUL (cycles)",
            angle: -90,
            position: "insideLeft",
          }}
        />

        <Tooltip
          formatter={(value) => [
            `${round(value, 2)} cycles`,
            "Predicted RUL",
          ]}
          labelFormatter={(value) =>
            `Prediction Window ${value}`
          }
        />

        <Line
          type="monotone"
          dataKey="rul"
          name="Predicted RUL"
          strokeWidth={3}
          dot={{
            r: 3,
          }}
          activeDot={{
            r: 6,
          }}
        />
      </LineChart>
    </ResponsiveContainer>
  );
}

/* ============================================================
   DASHBOARD
============================================================ */

function Dashboard() {
  const [result, setResult] =
    useState(null);

  const [loading, setLoading] =
    useState(false);

  const [error, setError] =
    useState("");

  /* ==========================================================
     FILE UPLOAD + PREDICTION
  ========================================================== */

  const handleFileSelect = async (file) => {
    if (!file) return;

    setLoading(true);
    setError("");
    setResult(null);

    try {
      /* ======================================================
         1. PREDICTION
      ====================================================== */

      const formData = new FormData();

      formData.append("file", file);

      const predictionResponse =
        await axios.post(
          `${API}/predict`,
          formData,
          {
            headers: {
              "Content-Type":
                "multipart/form-data",
            },
            timeout: 120000,
          }
        );

      const prediction =
        predictionResponse.data || {};

      console.log(
        "Prediction Response:",
        prediction
      );

      /* ======================================================
         2. UNCERTAINTY
      ====================================================== */

      let uncertainty = {};

      try {
        const response =
          await axios.get(
            `${API}/uncertainty`,
            {
              timeout: 30000,
            }
          );

        uncertainty =
          response.data || {};
      } catch (e) {
        console.warn(
          "Uncertainty endpoint unavailable:",
          e
        );
      }

      /* ======================================================
         3. SHAP
      ====================================================== */

      let shap = [];

      try {
        const response =
          await axios.get(
            `${API}/shap`,
            {
              timeout: 120000,
            }
          );

        if (
          Array.isArray(
            response.data
          )
        ) {
          shap = response.data;
        } else if (
          Array.isArray(
            response.data?.features
          )
        ) {
          shap =
            response.data.features;
        }
      } catch (e) {
        console.warn(
          "SHAP endpoint unavailable:",
          e
        );
      }

      /* ======================================================
         4. GET PREDICTED RUL
      ====================================================== */

      const predictedRul =
        safeNumber(
          prediction.predicted_rul ??
          prediction.rul ??
          prediction.prediction
        );

      const averageRul =
        safeNumber(
          prediction.average_rul,
          predictedRul
        );

      const minimumRul =
        safeNumber(
          prediction.minimum_rul,
          predictedRul
        );

      const maximumRul =
        safeNumber(
          prediction.maximum_rul,
          predictedRul
        );

      const trend =
        safeNumber(
          prediction.prediction_trend
        );

      const backendRisk =
        prediction.risk ??
        "NORMAL";

      /* ======================================================
         5. RECOMMENDATION
      ====================================================== */

      const recommendationData =
        generateRecommendation(
          predictedRul,
          trend,
          backendRisk
        );

      /* ======================================================
         6. CONFIDENCE
      ====================================================== */

      const confidence =
        safeNumber(
          prediction.confidence ??
          uncertainty.confidence_percentage,
          0
        );

      const uncertaintyValue =
        safeNumber(
          prediction.uncertainty ??
          uncertainty.prediction_std,
          0
        );

      /* ======================================================
         7. CLEAN SHAP DATA
      ====================================================== */

      const cleanedShap = shap
        .map((item) => ({
          feature:
            item.feature ||
            item.name ||
            "Feature",

          value: Math.abs(
            safeNumber(
              item.mean_abs_shap ??
              item.shap_value ??
              item.value ??
              0
            )
          ),
        }))
        .filter((item) =>
          Number.isFinite(item.value)
        )
        .sort(
          (a, b) =>
            b.value - a.value
        )
        .slice(0, 8);

      /* ======================================================
         8. GET MULTIPLE PREDICTIONS
      ====================================================== */

      let predictions = [];

      if (
        Array.isArray(
          prediction.predictions
        )
      ) {
        predictions =
          prediction.predictions
            .map((value) =>
              safeNumber(value)
            )
            .filter((value) =>
              Number.isFinite(value)
            );
      }

      /*
         Support rul_predictions also
      */

      if (
        predictions.length === 0 &&
        Array.isArray(
          prediction.rul_predictions
        )
      ) {
        predictions =
          prediction.rul_predictions
            .map((value) =>
              safeNumber(value)
            )
            .filter((value) =>
              Number.isFinite(value)
            );
      }

      /* ======================================================
         9. FINAL RESULT
      ====================================================== */

      setResult({
        filename: file.name,

        rul: round(
          predictedRul,
          2
        ),

        average_rul: round(
          averageRul,
          2
        ),

        minimum_rul: round(
          minimumRul,
          2
        ),

        maximum_rul: round(
          maximumRul,
          2
        ),

        trend: round(
          trend,
          2
        ),

        confidence: round(
          confidence,
          1
        ),

        uncertainty: round(
          uncertaintyValue,
          2
        ),

        uncertainty_level:
          prediction.uncertainty_level ??
          uncertainty.uncertainty_level ??
          "Not Available",

        risk:
          backendRisk,

        recommendation:
          recommendationData.title,

        recommendationDetail:
          recommendationData.detail,

        recommendationLevel:
          recommendationData.level,

        predictions,

        shap: cleanedShap,
      });

    } catch (err) {
      console.error(
        "Prediction error:",
        err
      );

      if (err.response) {
        setError(
          err.response.data?.detail ||
          "Backend returned an error."
        );
      } else if (err.request) {
        setError(
          "Cannot connect to FastAPI backend. Make sure the backend is running on port 8000."
        );
      } else {
        setError(
          "Prediction failed. Please check the uploaded CSV file."
        );
      }
    } finally {
      setLoading(false);
    }
  };

  /* ==========================================================
     DISPLAY VALUES
  ========================================================== */

  const rul =
    result?.rul ?? null;

  const confidence =
    result?.confidence ?? null;

  const risk =
    result?.risk ??
    "Not Available";

  const recommendation =
    result?.recommendation ?? "";

  /* ==========================================================
     SHAP DATA
  ========================================================== */

  const shapData =
    Array.isArray(result?.shap)
      ? result.shap
      : [];

  /* ==========================================================
     RUL TREND DATA
  ========================================================== */

  const rulTrendData =
    result
      ? createPredictionTrend(
          result.predictions,
          result.rul
        )
      : [];

  /* ==========================================================
     RENDER
  ========================================================== */

  return (
    <div className="app">

      <Navbar />

      <main className="dashboard-container">

        {/* HERO */}

        <section className="hero-section">

          <span className="hero-label">
            AI-POWERED INDUSTRIAL MONITORING
          </span>

          <h1>
            Predictive Maintenance
            <span> Dashboard</span>
          </h1>

          <p>
            Predict equipment degradation,
            estimate Remaining Useful Life,
            understand model decisions using
            Explainable AI, and take proactive
            maintenance actions.
          </p>

        </section>

        {/* FILE UPLOAD */}

        <UploadFile
          onFileSelect={handleFileSelect}
          loading={loading}
        />

        {/* ERROR */}

        {error && (
          <div className="error-message">

            <div className="error-title">
              Prediction Failed
            </div>

            <p>{error}</p>

          </div>
        )}

        {/* MAIN CARDS */}

        {result && (

          <section className="dashboard-grid">

            <PredictionCard
              rul={rul}
              confidence={confidence}
            />

            <RiskCard
              risk={risk}
            />

            <RecommendationCard
              recommendation={recommendation}
            />

          </section>

        )}

        {/* ADDITIONAL RUL INFORMATION */}

        {result && (

          <section className="dashboard-grid">

            <div className="dashboard-card">

              <span className="card-label">
                AVERAGE RUL
              </span>

              <h3>
                {result.average_rul} cycles
              </h3>

            </div>

            <div className="dashboard-card">

              <span className="card-label">
                MINIMUM RUL
              </span>

              <h3>
                {result.minimum_rul} cycles
              </h3>

            </div>

            <div className="dashboard-card">

              <span className="card-label">
                MAXIMUM RUL
              </span>

              <h3>
                {result.maximum_rul} cycles
              </h3>

            </div>

            <div className="dashboard-card">

              <span className="card-label">
                RUL TREND
              </span>

              <h3>
                {result.trend >= 0 ? "+" : ""}
                {result.trend} cycles
              </h3>

            </div>

          </section>

        )}

        {/* ==================================================
            RUL PREDICTION + SHAP
            BOTH IN THE SAME ROW
        ================================================== */}

        {result && (

          <section className="prediction-shap-row">

            {/* RUL PREDICTION CHART */}

            <div className="dashboard-card chart-card rul-chart-card">

              <div className="card-top">

                <div>

                  <span className="card-label">
                    EQUIPMENT MONITORING
                  </span>

                  <h3>
                    RUL Prediction Trend
                  </h3>

                </div>

                <div className="card-icon">
                  ⌁
                </div>

              </div>

              {rulTrendData.length > 0 ? (

                <div
                  style={{
                    width: "100%",
                    height: 350,
                  }}
                >

                  <ResponsiveRULChart
                    data={rulTrendData}
                  />

                </div>

              ) : (

                <div className="chart-empty">

                  <p>
                    Prediction data is not available.
                  </p>

                </div>

              )}

            </div>

            {/* SHAP CHART */}

            <div className="shap-chart-container">

              <ShapChart
                data={shapData}
              />

            </div>

          </section>

        )}

        {/* INITIAL SCREEN */}

        {!result &&
          !loading &&
          !error && (

            <section className="empty-dashboard">

              <div className="empty-dashboard-icon">
                ◈
              </div>

              <h2>
                Ready for Prediction
              </h2>

              <p>
                Upload your equipment sensor
                CSV file to generate RUL
                prediction, confidence, risk
                assessment, maintenance
                recommendations and
                SHAP-based explanations.
              </p>

            </section>

          )}

      </main>

    </div>
  );
}

export default Dashboard;