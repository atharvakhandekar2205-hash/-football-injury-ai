import { useCallback, useEffect, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  Cpu,
  RefreshCw,
  ShieldAlert,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { apiFetch } from '../api/client';
import './Modules.css';

interface MetricRow {
  Model: string;
  MAE: number;
  RMSE: number;
  R2: number;
  Features?: number;
}

interface ModelArtifact {
  key: string;
  name: string;
  path: string;
  task: string;
  test_samples: number;
  test_metrics: Record<string, number>;
  exists: boolean;
  loadable_in_backend_venv: boolean;
  detail: string;
}

interface ModelPerformanceResponse {
  injury_classifier: {
    status: string;
    model_trained: boolean;
    accuracy: number | null;
    probability_calibration: string;
    risk_classification: string;
  };
  workload_forecasting: {
    task: string;
    not_an_injury_model: boolean;
    aligned_123_comparison: MetricRow[];
    fair_23_fusion_comparison: MetricRow[];
    modality_ablation_123: MetricRow[];
    tabular_test_comparison: MetricRow[];
    artifacts: ModelArtifact[];
  };
  disclaimer: string;
}

interface WorkloadForecastResponse {
  model: string;
  player_name: string;
  input_date: string;
  current_day_distance_m: number;
  predicted_next_day_distance_m: number;
  actual_next_day_distance_m: number | null;
  absolute_error_m: number | null;
  disclaimer: string;
}

interface Props {
  onBack: () => void;
}

export function ModelPerformance({ onBack }: Props) {
  const [data, setData] = useState<ModelPerformanceResponse | null>(null);
  const [samples, setSamples] = useState<Array<{ player_name: string; date: string; total_distance_m: number }>>([]);
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [forecast, setForecast] = useState<WorkloadForecastResponse | null>(null);
  const [predicting, setPredicting] = useState(false);

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const loadAll = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const [perf, ridge] = await Promise.all([
        apiFetch<ModelPerformanceResponse>('/api/capstone/models/performance'),
        apiFetch<{ sample_records: Array<{ player_name: string; date: string; total_distance_m: number }> }>(
          '/api/explainability/shap?model=ridge',
        ),
      ]);
      setData(perf);
      setSamples(ridge.sample_records);
      setSelectedIdx(0);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load model performance');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  const runForecast = async () => {
    if (samples.length === 0) return;
    const item = samples[selectedIdx];
    setPredicting(true);
    try {
      const res = await apiFetch<WorkloadForecastResponse>('/api/capstone/models/workload/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ player_name: item.player_name, date: item.date }),
      });
      setForecast(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Prediction request failed');
    } finally {
      setPredicting(false);
    }
  };

  return (
    <div className="page-content module-page">
      <div className="module-header">
        <div>
          <button className="back-button" onClick={onBack}>
            <ArrowLeft size={15} /> Back to overview
          </button>
          <div className="eyebrow">
            <span className="eyebrow-line" /> MODEL PERFORMANCE &amp; INFERENCE
          </div>
          <h1>
            Model <em>performance</em>
          </h1>
          <p>
            Verified held-out test metrics across XGBoost, LSTM, Temporal Transformer, Ridge
            Regression, and Multimodal Fusion for next-day workload forecasting.
          </p>
        </div>

        <button className="button-primary" onClick={() => void loadAll()} disabled={loading}>
          <RefreshCw size={15} className={loading ? 'spin' : ''} />
          Refresh metrics
        </button>
      </div>

      {error && (
        <div className="api-error">
          <AlertTriangle size={17} />
          <div>
            <strong>Model performance error</strong>
            <span>{error}</span>
          </div>
        </div>
      )}

      {data && (
        <>
          <div className="callout-banner danger">
            <ShieldAlert size={18} />
            <div>
              <strong>INJURY CLASSIFIER: {data.injury_classifier.status}</strong>
              {data.injury_classifier.probability_calibration}. {data.disclaimer}
            </div>
          </div>

          <div className="two-col-grid">
            <section className="surface-card chart-card">
              <span className="section-overline">ALIGNED 123-SAMPLE TEST COMPARISON</span>
              <h3 style={{ margin: '6px 0 4px' }}>Next-day workload R² comparison</h3>
              <div className="chart-container">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={data.workload_forecasting.aligned_123_comparison}>
                    <CartesianGrid stroke="#223247" strokeDasharray="3 5" vertical={false} />
                    <XAxis dataKey="Model" tick={{ fill: '#c5d4e7', fontSize: 10 }} />
                    <YAxis tick={{ fill: '#7589a3', fontSize: 9 }} domain={[0, 0.4]} />
                    <Tooltip
                      contentStyle={{
                        background: '#0e1929',
                        border: '1px solid rgba(153,176,207,0.2)',
                        borderRadius: 9,
                        fontSize: 11,
                      }}
                    />
                    <Bar dataKey="R2" name="Test R²" fill="#b9f36b" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </section>

            <section className="surface-card chart-card">
              <span className="section-overline">MODALITY ABLATION (123 TEST SAMPLES)</span>
              <h3 style={{ margin: '6px 0 4px' }}>GPS vs GPS+IMU vs GPS+IMU+HR (MAE in m)</h3>
              <div className="chart-container">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={data.workload_forecasting.modality_ablation_123}>
                    <CartesianGrid stroke="#223247" strokeDasharray="3 5" vertical={false} />
                    <XAxis dataKey="Model" tick={{ fill: '#c5d4e7', fontSize: 10 }} />
                    <YAxis tick={{ fill: '#7589a3', fontSize: 9 }} domain={[2000, 2500]} />
                    <Tooltip
                      contentStyle={{
                        background: '#0e1929',
                        border: '1px solid rgba(153,176,207,0.2)',
                        borderRadius: 9,
                        fontSize: 11,
                      }}
                    />
                    <Bar dataKey="MAE" name="Test MAE (m)" fill="#58a6ff" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </section>
          </div>

          <section className="surface-card chart-card">
            <span className="section-overline">LIVE WORKLOAD INFERENCE (RIDGE REGRESSION)</span>
            <h3 style={{ margin: '6px 0 4px' }}>
              Forecast next-day GPS distance from real player features
            </h3>
            <p style={{ margin: 0, fontSize: 10, color: '#8295ae' }}>
              Runs the loaded <code>best_model.joblib</code> pipeline on a held-out/quality-filtered
              feature vector. Outputs distance in meters only (not injury risk).
            </p>

            <div style={{ display: 'flex', gap: 10, marginTop: 12, flexWrap: 'wrap' }}>
              <select
                className="select-dark"
                style={{ flex: 1, minWidth: 240 }}
                value={selectedIdx}
                onChange={(e) => setSelectedIdx(Number(e.target.value))}
                aria-label="Select workload observation"
              >
                {samples.map((s, idx) => (
                  <option key={`${s.player_name}-${s.date}`} value={idx}>
                    {s.date} · {s.player_name.slice(0, 14)}… (current {Math.round(s.total_distance_m)}m)
                  </option>
                ))}
              </select>
              <button className="button-primary" onClick={() => void runForecast()} disabled={predicting}>
                <Cpu size={14} />
                {predicting ? 'Running inference…' : 'Predict next-day distance'}
              </button>
            </div>

            {forecast && (
              <div className="kpi-grid-4" style={{ marginTop: 14 }}>
                <div className="kpi-tile">
                  <span className="kpi-tile-label">Current Day Distance</span>
                  <span className="kpi-tile-value">{forecast.current_day_distance_m} m</span>
                  <span className="kpi-tile-sub">{forecast.input_date}</span>
                </div>
                <div className="kpi-tile">
                  <span className="kpi-tile-label">Predicted Next-Day</span>
                  <span className="kpi-tile-value lime">{forecast.predicted_next_day_distance_m} m</span>
                  <span className="kpi-tile-sub">{forecast.model}</span>
                </div>
                <div className="kpi-tile">
                  <span className="kpi-tile-label">Actual Next-Day</span>
                  <span className="kpi-tile-value blue">
                    {forecast.actual_next_day_distance_m ?? '—'} m
                  </span>
                  <span className="kpi-tile-sub">Ground truth GPS distance</span>
                </div>
                <div className="kpi-tile">
                  <span className="kpi-tile-label">Absolute Error</span>
                  <span className="kpi-tile-value amber">{forecast.absolute_error_m ?? '—'} m</span>
                  <span className="kpi-tile-sub">Not an injury prediction</span>
                </div>
              </div>
            )}
          </section>

          <section className="surface-card chart-card">
            <span className="section-overline">MODEL ARTIFACTS &amp; RUNTIME VERIFICATION</span>
            <h3 style={{ margin: '6px 0 4px' }}>Checkpoint inventory &amp; evaluated metrics</h3>
            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>Task</th>
                    <th>Test N</th>
                    <th>MAE (m)</th>
                    <th>RMSE (m)</th>
                    <th>R²</th>
                    <th>Artifact Status</th>
                    <th>Backend Loadable</th>
                  </tr>
                </thead>
                <tbody>
                  {data.workload_forecasting.artifacts.map((art) => (
                    <tr key={art.key}>
                      <td>
                        <strong>{art.name}</strong>
                        <div style={{ fontSize: 9, color: '#6e829b' }}>{art.path}</div>
                      </td>
                      <td>{art.task}</td>
                      <td>{art.test_samples}</td>
                      <td>{art.test_metrics.MAE ?? '—'}</td>
                      <td>{art.test_metrics.RMSE ?? '—'}</td>
                      <td>{art.test_metrics.R2 ?? '—'}</td>
                      <td>
                        <span className={`status-pill ${art.exists ? 'ready' : 'not-trained'}`}>
                          <CheckCircle2 size={11} /> {art.exists ? 'Present' : 'Missing'}
                        </span>
                      </td>
                      <td>
                        <span className={`status-pill ${art.loadable_in_backend_venv ? 'ready' : 'amber'}`}>
                          {art.loadable_in_backend_venv ? 'Loaded' : 'Other venv'}
                        </span>
                        <div style={{ fontSize: 9, color: '#6e829b', marginTop: 3 }}>{art.detail}</div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <section className="surface-card chart-card">
            <span className="section-overline">FAIR FUSION COMPARISON (23 HOLDOUT OBSERVATIONS)</span>
            <h3 style={{ margin: '6px 0 4px' }}>Base models vs Ridge Stacking Fusion</h3>
            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>MAE (m)</th>
                    <th>RMSE (m)</th>
                    <th>R²</th>
                  </tr>
                </thead>
                <tbody>
                  {data.workload_forecasting.fair_23_fusion_comparison.map((row) => (
                    <tr key={row.Model}>
                      <td><strong>{row.Model}</strong></td>
                      <td>{row.MAE}</td>
                      <td>{row.RMSE}</td>
                      <td>{row.R2}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}

      {loading && !data && <div className="loading-box">Loading verified model evaluations…</div>}
    </div>
  );
}
