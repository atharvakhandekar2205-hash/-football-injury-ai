import { useCallback, useEffect, useState } from 'react';
import { AlertTriangle, ArrowLeft, CheckCircle2, RefreshCw, Settings2 } from 'lucide-react';
import { API_BASE, apiFetch, type CapstoneSummary } from '../api/client';
import './Modules.css';

interface HealthResponse {
  status: string;
  database: string;
}

interface Props {
  onBack: () => void;
}

export function SettingsView({ onBack }: Props) {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [summary, setSummary] = useState<CapstoneSummary | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const checkSystem = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const [h, s] = await Promise.all([
        apiFetch<HealthResponse>('/api/health'),
        apiFetch<CapstoneSummary>('/api/capstone/summary'),
      ]);
      setHealth(h);
      setSummary(s);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to reach backend API');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void checkSystem();
  }, [checkSystem]);

  return (
    <div className="page-content module-page">
      <div className="module-header">
        <div>
          <button className="back-button" onClick={onBack}>
            <ArrowLeft size={15} /> Back to overview
          </button>
          <div className="eyebrow">
            <span className="eyebrow-line" /> SYSTEM CONFIGURATION
          </div>
          <h1>
            Workspace <em>settings</em>
          </h1>
          <p>Live API connectivity, database diagnostics, and safety policy configuration.</p>
        </div>
        <button className="button-primary" onClick={() => void checkSystem()} disabled={loading}>
          <RefreshCw size={15} className={loading ? 'spin' : ''} />
          Run health check
        </button>
      </div>

      {error && (
        <div className="api-error">
          <AlertTriangle size={17} />
          <div>
            <strong>Backend health check failed</strong>
            <span>{error}</span>
          </div>
          <button onClick={() => void checkSystem()}>Retry</button>
        </div>
      )}

      <div className="kpi-grid-3">
        <div className="kpi-tile">
          <span className="kpi-tile-label">Backend Endpoint</span>
          <span className="kpi-tile-value blue" style={{ fontSize: 16 }}>
            {API_BASE}
          </span>
          <span className="kpi-tile-sub">Configured via VITE_API_BASE_URL</span>
        </div>
        <div className="kpi-tile">
          <span className="kpi-tile-label">FastAPI &amp; SQLite Status</span>
          <span className="kpi-tile-value lime">
            {health ? `${health.status.toUpperCase()} (${health.database})` : loading ? 'Checking…' : 'Offline'}
          </span>
          <span className="kpi-tile-sub">OpenAPI docs available at /docs</span>
        </div>
        <div className="kpi-tile">
          <span className="kpi-tile-label">Injury Prediction Guardrail</span>
          <span className="kpi-tile-value red">{summary?.model_status ?? 'NOT TRAINED'}</span>
          <span className="kpi-tile-sub">Untrained inference strictly blocked</span>
        </div>
      </div>

      <section className="surface-card chart-card">
        <div className="card-heading">
          <div>
            <span className="section-overline">ACTIVE MODULE STATUS</span>
            <h3>Capstone integration checklist</h3>
          </div>
          <Settings2 size={18} className="heading-muted-icon" />
        </div>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, marginTop: 14 }}>
          <span className="status-pill ready"><CheckCircle2 size={11} /> Dashboard API connected</span>
          <span className="status-pill ready"><CheckCircle2 size={11} /> 20 Players &amp; Profiles</span>
          <span className="status-pill ready"><CheckCircle2 size={11} /> Performance &amp; Sprint Bouts</span>
          <span className="status-pill ready"><CheckCircle2 size={11} /> Workload Analytics &amp; Proxies</span>
          <span className="status-pill ready"><CheckCircle2 size={11} /> Data Operations &amp; Quality</span>
          <span className="status-pill ready"><CheckCircle2 size={11} /> Video Upload &amp; Storage</span>
          <span className="status-pill ready"><CheckCircle2 size={11} /> Workload SHAP (Fitted Models)</span>
          <span className="status-pill pending">Pose Estimation: PENDING</span>
          <span className="status-pill not-trained">Injury Classifier: NOT TRAINED</span>
        </div>
      </section>
    </div>
  );
}
