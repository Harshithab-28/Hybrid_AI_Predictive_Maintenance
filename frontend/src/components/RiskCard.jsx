function RiskCard({ risk }) {
  const riskText = risk || "Not Available";
  const normalized = String(riskText).toLowerCase();

  let riskClass = "unknown";

  if (normalized.includes("low")) {
    riskClass = "low";
  } else if (normalized.includes("medium") || normalized.includes("moderate")) {
    riskClass = "medium";
  } else if (
    normalized.includes("high") ||
    normalized.includes("critical")
  ) {
    riskClass = "high";
  }

  return (
    <div className="dashboard-card">
      <div className="card-top">
        <div>
          <span className="card-label">EQUIPMENT CONDITION</span>
          <h3>Risk Assessment</h3>
        </div>

        <div className="card-icon">⚠</div>
      </div>

      <div className={`risk-box risk-${riskClass}`}>
        <span className="risk-dot"></span>

        <div>
          <span>Current Risk</span>
          <strong>{riskText}</strong>
        </div>
      </div>

      <p className="card-description">
        Risk is dynamically assessed using the predicted equipment degradation
        and remaining useful life.
      </p>
    </div>
  );
}

export default RiskCard;