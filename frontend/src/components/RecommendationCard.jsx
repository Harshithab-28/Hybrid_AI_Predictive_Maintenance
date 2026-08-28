function RecommendationCard({ recommendation }) {
  const text =
    recommendation ||
    "Upload equipment sensor data to generate a maintenance recommendation.";

  return (
    <div className="dashboard-card">
      <div className="card-top">
        <div>
          <span className="card-label">MAINTENANCE ACTION</span>
          <h3>Recommendation</h3>
        </div>

        <div className="card-icon">🔧</div>
      </div>

      <div className="recommendation-box">
        <div className="recommendation-check">✓</div>

        <p>{text}</p>
      </div>
    </div>
  );
}

export default RecommendationCard;