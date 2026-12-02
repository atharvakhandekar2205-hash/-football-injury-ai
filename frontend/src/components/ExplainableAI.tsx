import { useCallback, useEffect, useState } from 'react';
import { AlertTriangle, ArrowLeft, BrainCircuit, RefreshCw, ShieldAlert } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { apiFetch } from '../api/client';
import './Modules.css';

interface ExplainabilityStatus {
  injury_risk_shap: {
    available: boolean;
    status: string;
    message: string;
  };
  workload_forecasting_shap: {
    available: boolean;
    disclaimer: string;
    models: Array<{
      key: string;
      name: string;
      task: string;
      shap_method: string;
      available: boolean;
      metrics: Record<string, number>;
    }>;
  };
}

interface ShapDetailResponse {
  model: string;
  model_label: string;
  task: string;
  shap_method: string;
  feature_importance: Array<{ feature: string; mean_absolute_shap: number }>;
  sample_records: Array<{ player_name: string; date: string; total_distance_m: number }>;
}

interface LiveShapResult {
  model_label: string;
  task: string;
  player_name: string;
  date: string;
  base_value_distance_m: number;
  predicted_next_day_distance_m: number;
  actual_next_day_distance_m: number | null;
  contributions: Array<{
    feature: string;
    feature_value: number | null;
    shap_value: number;
    abs_shap: number;
  }>;
  disclaimer: string;
}

interface Props {
  onBack: () => void;
}

export function ExplainableAI({ onBack }: Props) {
  const [status, setStatus] = useState<ExplainabilityStatus | null>(null);
  const [selectedModel, setSelectedModel] = useState('ridge');
  const [shapData, setShapData] = useState<ShapDetailResponse | null>(null);
  const [selectedSampleIdx, setSelectedSampleIdx] = useState(0);
  const [liveResult, setLiveResult] = useState<LiveShapResult | null>(null);

  const [loading, setLoading] = useState(true);
  const [computing, setComputing] = useState(false);
  const [error, setError] = useState('');

  const loadStatusAndModel = useCallback(async (modelKey: string) => {
    setLoading(true);
    setError('');
    try {
      const [st, sp] = await Promise.all([
        apiFetch<ExplainabilityStatus>('/api/explainability/status'),
        apiFetch<ShapDetailResponse>(`/api/explainability/shap?model=${modelKey}`),
      ]);
      setStatus(st);
      setShapData(sp);
      setSelectedSampleIdx(0);
      setLiveResult(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load SHAP explainability');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadStatusAndModel(selectedModel);
  }, [loadStatusAndModel, selectedModel]);

  const runLiveShap = async () => {
    if (!shapData || shapData.sample_records.length === 0) return;
    const sample = shapData.sample_records[selectedSampleIdx];
    setComputing(true);
    setError('');
    try {
      const res = await apiFetch<LiveShapResult>('/api/explainability/shap/compute', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ player_name: sample.player_name, date: sample.date }),
      });
      setLiveResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to compute live SHAP');
    } finally {
      setComputing(false);
    }
  };

  const topFeatures = (shapData?.feature_importance ?? []).slice(0, 12);

  return (
    <div className="page-content module-page">
      <div className="module-header">
        <div>
          <button className="back-button" onClick={onBack}>
            <ArrowLeft size={15} /> Back to overview
          </button>
          <div className="eyebrow">
            <span className="eyebrow-line" /> EXPLAINABLE AI (SHAP)
          </div>
          <h1>
            SHAP <em>explainability</em>
          </h1>
          <p>
            Real SHAP feature attributions computed strictly from fitted models. Injury-risk SHAP
            remains locked while the injury model is NOT TRAINED.
          </p>
        </div>

        <button
          className="button-primary"
          onClick={() => void loadStatusAndModel(selectedModel)}
          disabled={loading}
        >
          <RefreshCw size={15} className={loading ? 'spin' : ''} />
          Refresh SHAP
        </button>
      </div>

      {status && (
        <>
          <div className="callout-banner danger">
            <ShieldAlert size={18} />
            <div>
              <strong>INJURY RISK SHAP: {status.injury_risk_shap.status}</strong>
              {status.injury_risk_shap.message}
            </div>
          </div>

          <div className="callout-banner info">
            <BrainCircuit size={18} />
            <div>
              <strong>WORKLOAD FORECASTING SHAP (REAL FITTED MODELS)</strong>
              {status.workload_forecasting_shap.disclaimer}
            </div>
          </div>
        </>
      )}

      {error && (
        <div className="api-error">
          <AlertTriangle size={17} />
          <div>
            <strong>Explainability error</strong>
            <span>{error}</span>
          </div>
        </div>
      )}

      {status && (
        <section className="surface-card chart-card">
          <span className="section-overline">SELECT FITTED WORKLOAD MODEL</span>
          <div className="chip-group">
            {status.workload_forecasting_shap.models.map((m) => (
              <button
                key={m.key}
                className={`player-chip ${selectedModel === m.key ? 'selected' : ''}`}
                disabled={!m.available}
                onClick={() => setSelectedModel(m.key)}
              >
                {m.name}
                {m.metrics?.R2 != null ? ` (R²=${m.metrics.R2})` : ''}
              </button>
            ))}
          </div>
        </section>
      )}

      {shapData && (
        <div className="two-col-grid">
          <section className="surface-card chart-card">
            <span className="section-overline">GLOBAL FEATURE IMPORTANCE</span>
            <h3 style={{ margin: '6px 0 4px' }}>{shapData.model_label}</h3>
            <p style={{ margin: 0, fontSize: 10, color: '#8295ae' }}>
              Method: {shapData.shap_method} · Task: {shapData.task}
            </p>
            <div className="chart-container" style={{ height: 340 }}>
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={[...topFeatures].reverse()} layout="vertical" margin={{ left: 30, right: 16 }}>
                  <CartesianGrid stroke="#223247" strokeDasharray="3 5" horizontal={false} />
                  <XAxis type="number" tick={{ fill: '#7589a3', fontSize: 9 }} />
                  <YAxis
                    type="category"
                    dataKey="feature"
                    width={165}
                    tick={{ fill: '#c5d4e7', fontSize: 9 }}
                  />
                  <Tooltip
                    contentStyle={{
                      background: '#0e1929',
                      border: '1px solid rgba(153,176,207,0.2)',
                      borderRadius: 9,
                      fontSize: 11,
                    }}
                  />
                  <Bar dataKey="mean_absolute_shap" name="Mean |SHAP|" fill="#b9f36b" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </section>

          <section className="surface-card chart-card">
            <span className="section-overline">LIVE PER-SESSION SHAP (RIDGE LINEAREXPLAINER)</span>
            <h3 style={{ margin: '6px 0 4px' }}>Explain a real player-day prediction</h3>

            {selectedModel !== 'ridge' ? (
              <div className="empty-state-box">
                <BrainCircuit size={24} />
                <strong>Live single-session SHAP is enabled on Ridge Regression</strong>
                <span>
                  Select &ldquo;Ridge Regression (Live SHAP)&rdquo; above to run live{' '}
                  <code>shap.LinearExplainer</code> on any real player-day feature vector.
                </span>
              </div>
            ) : (
              <>
                <div style={{ display: 'flex', gap: 10, marginTop: 12, flexWrap: 'wrap' }}>
                  <select
                    className="select-dark"
                    style={{ flex: 1, minWidth: 220 }}
                    value={selectedSampleIdx}
                    onChange={(e) => setSelectedSampleIdx(Number(e.target.value))}
                    aria-label="Select player-day sample"
                  >
                    {shapData.sample_records.map((rec, idx) => (
                      <option key={`${rec.player_name}-${rec.date}`} value={idx}>
                        {rec.date} · {rec.player_name.slice(0, 14)}… (dist{' '}
                        {Math.round(rec.total_distance_m)}m)
                      </option>
                    ))}
                  </select>
                  <button
                    className="button-primary"
                    onClick={() => void runLiveShap()}
                    disabled={computing}
                  >
                    {computing ? 'Computing…' : 'Compute live SHAP'}
                  </button>
                </div>

                {liveResult ? (
                  <>
                    <div className="kpi-grid-3" style={{ marginTop: 14 }}>
                      <div className="kpi-tile">
                        <span className="kpi-tile-label">Base Value</span>
                        <span className="kpi-tile-value">{liveResult.base_value_distance_m} m</span>
                      </div>
                      <div className="kpi-tile">
                        <span className="kpi-tile-label">Predicted Next-Day</span>
                        <span className="kpi-tile-value lime">
                          {liveResult.predicted_next_day_distance_m} m
                        </span>
                      </div>
                      <div className="kpi-tile">
                        <span className="kpi-tile-label">Actual Next-Day</span>
                        <span className="kpi-tile-value blue">
                          {liveResult.actual_next_day_distance_m ?? '—'} m
                        </span>
                      </div>
                    </div>

                    <div className="chart-container" style={{ height: 240 }}>
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart
                          data={liveResult.contributions.slice(0, 8).reverse()}
                          layout="vertical"
                          margin={{ left: 25, right: 14 }}
                        >
                          <CartesianGrid stroke="#223247" strokeDasharray="3 5" horizontal={false} />
                          <XAxis type="number" tick={{ fill: '#7589a3', fontSize: 9 }} />
                          <YAxis
                            type="category"
                            dataKey="feature"
                            width={150}
                            tick={{ fill: '#c5d4e7', fontSize: 9 }}
                          />
                          <Tooltip
                            contentStyle={{
                              background: '#0e1929',
                              border: '1px solid rgba(153,176,207,0.2)',
                              borderRadius: 9,
                              fontSize: 11,
                            }}
                          />
                          <Bar dataKey="shap_value" name="SHAP contribution (m)">
                            {liveResult.contributions
                              .slice(0, 8)
                              .reverse()
                              .map((entry) => (
                                <Cell
                                  key={entry.feature}
                                  fill={entry.shap_value >= 0 ? '#b9f36b' : '#ff6680'}
                                />
                              ))}
                          </Bar>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </>
                ) : (
                  <div className="empty-state-box">
                    Select a real player session above and click <strong>Compute live SHAP</strong>{' '}
                    to inspect positive/negative feature attributions.
                  </div>
                )}
              </>
            )}
          </section>
        </div>
      )}

      {loading && !shapData && <div className="loading-box">Loading real SHAP explanations…</div>}
    </div>
  );
}
