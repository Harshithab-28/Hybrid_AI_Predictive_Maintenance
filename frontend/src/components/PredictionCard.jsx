function PredictionCard({ rul, confidence }) {
  const hasRul = rul !== null && rul !== undefined && rul !== "";
  const hasConfidence =
    confidence !== null &&
    confidence !== undefined &&
    confidence !== "";

  const confidenceValue = hasConfidence
    ? Math.min(Math.max(Number(confidence), 0), 100)
    : 0;

  return (
    <div className="dashboard-card prediction-card">
      <div className="card-top">
        <div>
          <span className="card-label">REMAINING USEFUL LIFE</span>
          <h3>RUL Prediction</h3>
        </div>

        <div className="card-icon">⏱</div>
      </div>

      <div className="rul-value">
        {hasRul ? (
          <>
            <strong>{Number(rul).toFixed(1)}</strong>
            <span>cycles</span>
          </>
        ) : (
          <strong className="placeholder-value">--</strong>
        )}
      </div>

      <div className="confidence-header">
        <span>Prediction Confidence</span>
        <strong>
          {hasConfidence ? `${confidenceValue.toFixed(1)}%` : "--"}
        </strong>
      </div>

      <div className="confidence-bar">
        <div
          className="confidence-progress"
          style={{ width: `${confidenceValue}%` }}
        ></div>
      </div>
    </div>
  );
}

export default PredictionCard;