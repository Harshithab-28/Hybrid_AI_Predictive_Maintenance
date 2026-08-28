import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
} from "recharts";

function SensorChart({ data }) {
  const chartData = Array.isArray(data) ? data : [];

  // Get numeric sensor columns dynamically
  const sensorKeys =
    chartData.length > 0
      ? Object.keys(chartData[0]).filter(
          (key) =>
            key !== "cycle" &&
            key !== "rul" &&
            key !== "time" &&
            typeof chartData[0][key] === "number"
        )
      : [];

  return (
    <div className="dashboard-card chart-card">
      <div className="card-top">
        <div>
          <span className="card-label">
            SENSOR MONITORING
          </span>

          <h3>
            Equipment Sensor Trends
          </h3>
        </div>

        <div className="card-icon">
          ◉
        </div>
      </div>

      {chartData.length > 0 &&
      sensorKeys.length > 0 ? (
        <div className="chart-wrapper">
          <ResponsiveContainer
            width="100%"
            height={330}
          >
            <LineChart
              data={chartData}
              margin={{
                top: 10,
                right: 20,
                left: 0,
                bottom: 10,
              }}
            >
              <CartesianGrid
                strokeDasharray="3 3"
              />

              <XAxis
                dataKey="cycle"
                label={{
                  value: "Cycle",
                  position: "insideBottom",
                  offset: -5,
                }}
              />

              <YAxis
                label={{
                  value: "Sensor Value",
                  angle: -90,
                  position: "insideLeft",
                }}
              />

              <Tooltip />

              <Legend />

              {sensorKeys.slice(0, 5).map(
                (sensor) => (
                  <Line
                    key={sensor}
                    type="monotone"
                    dataKey={sensor}
                    name={sensor}
                    strokeWidth={2}
                    dot={false}
                  />
                )
              )}
            </LineChart>
          </ResponsiveContainer>
        </div>
      ) : (
        <div className="chart-empty">
          <div>
            ◉
          </div>

          <p>
            Sensor data will appear here
            after prediction.
          </p>
        </div>
      )}
    </div>
  );
}

export default SensorChart;