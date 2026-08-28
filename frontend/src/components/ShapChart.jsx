import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
} from "recharts";

function ShapChart({ data }) {
  const chartData = Array.isArray(data) ? data : [];

  return (
    <div className="dashboard-card chart-card">
      <div className="card-top">
        <div>
          <span className="card-label">EXPLAINABLE AI</span>
          <h3>SHAP Feature Importance</h3>
        </div>

        <div className="card-icon">✦</div>
      </div>

      {chartData.length > 0 ? (
        <div className="chart-wrapper">
          <ResponsiveContainer width="100%" height={330}>
            <BarChart
              data={chartData}
              layout="vertical"
              margin={{
                top: 10,
                right: 20,
                left: 20,
                bottom: 10,
              }}
            >
              <CartesianGrid strokeDasharray="3 3" />

              <XAxis type="number" />

              <YAxis
                type="category"
                dataKey="feature"
                width={120}
              />

              <Tooltip />

              <Bar
                dataKey="value"
                name="SHAP Value"
                radius={[0, 5, 5, 0]}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
      ) : (
        <div className="chart-empty">
          <div>✦</div>
          <p>
            SHAP feature importance will appear here after prediction.
          </p>
        </div>
      )}
    </div>
  );
}

export default ShapChart;