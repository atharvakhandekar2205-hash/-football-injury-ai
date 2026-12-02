import { useCallback, useEffect, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  Download,
  FileText,
  RefreshCw,
} from 'lucide-react';
import { API_BASE, apiFetch } from '../api/client';
import './Modules.css';

interface CapstoneReportResponse {
  project: string;
  dataset_summary: {
    players: number;
    parquet_files: number;
    daily_player_records: number;
    raw_observations: number;
    timestamp_level_rows: number;
    gps_dropout_percent: number;
    date_min: string;
    date_max: string;
  };
  squad_performance: {
    total_distance_km: number;
    total_high_speed_distance_km: number;
    total_sprint_distance_km: number;
    total_sprint_count: number | null;
    squad_mean_speed_m_s: number;
    squad_max_speed_m_s: number;
    squad_mean_heart_rate_valid_only: number | null;
    hr_valid_session_percent: number;
  };
  injury_model_status: {
    status: string;
    overlapping_gps_injury_dates: number;
    disclaimer: string;
  };
  workload_models_summary: {
    aligned_123_comparison: Array<{ Model: string; MAE: number; RMSE: number; R2: number }>;
    tabular_test_comparison: Array<{ Model: string; MAE: number; RMSE: number; R2: number }>;
  };
  video_pipeline_status: {
    upload_infrastructure: string;
    pose_estimation_status: string;
    uploaded_videos_count: number;
    offline_benchmark_samples: number;
  };
  explainability_status: {
    injury_risk_shap: string;
    workload_models_count: number;
  };
  quality_notes: string[];
  remaining_limitations: string[];
}

interface Props {
  onBack: () => void;
}

export function ReportsView({ onBack }: Props) {
  const [report, setReport] = useState<CapstoneReportResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const loadReport = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const res = await apiFetch<CapstoneReportResponse>('/api/capstone/reports');
      setReport(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to generate capstone report');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadReport();
  }, [loadReport]);

  const downloadJsonBundle = () => {
    if (!report) return;
    const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'footballai_capstone_report.json';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="page-content module-page">
      <div className="module-header">
        <div>
          <button className="back-button" onClick={onBack}>
            <ArrowLeft size={15} /> Back to overview
          </button>
          <div className="eyebrow">
            <span className="eyebrow-line" /> CAPSTONE REPORTS &amp; EXPORTS
          </div>
          <h1>
            Auditable <em>reports</em>
          </h1>
          <p>
            Export verified squad metrics, dataset quality audits, model evaluations, and known
            limitations directly from the live backend.
          </p>
        </div>

        <div className="module-actions">
          <a
            className="button-secondary"
            href={`${API_BASE}/api/capstone/reports/squad.csv`}
            download="footballai_squad_report.csv"
            style={{ textDecoration: 'none' }}
          >
            <Download size={14} /> Export Squad CSV
          </a>
          <button className="button-secondary" onClick={downloadJsonBundle} disabled={!report}>
            <FileText size={14} /> Export Audit JSON
          </button>
          <button className="button-primary" onClick={() => void loadReport()} disabled={loading}>
            <RefreshCw size={14} className={loading ? 'spin' : ''} />
            Refresh
          </button>
        </div>
      </div>

      {error && (
        <div className="api-error">
          <AlertTriangle size={17} />
          <div>
            <strong>Report generation error</strong>
            <span>{error}</span>
          </div>
        </div>
      )}

      {report && (
        <>
          <div className="kpi-grid-4">
            <div className="kpi-tile">
              <span className="kpi-tile-label">Dataset Coverage</span>
              <span className="kpi-tile-value lime">{report.dataset_summary.players} players</span>
              <span className="kpi-tile-sub">
                {report.dataset_summary.parquet_files} files ·{' '}
                {report.dataset_summary.date_min} → {report.dataset_summary.date_max}
              </span>
            </div>
            <div className="kpi-tile">
              <span className="kpi-tile-label">Squad Workload Total</span>
              <span className="kpi-tile-value blue">
                {report.squad_performance.total_distance_km.toLocaleString()} km
              </span>
              <span className="kpi-tile-sub">
                {report.squad_performance.total_sprint_count ?? 0} sustained sprint bouts
              </span>
            </div>
            <div className="kpi-tile">
              <span className="kpi-tile-label">Injury Classifier</span>
              <span className="kpi-tile-value red">{report.injury_model_status.status}</span>
              <span className="kpi-tile-sub">
                {report.injury_model_status.overlapping_gps_injury_dates} aligned injury dates
              </span>
            </div>
            <div className="kpi-tile">
              <span className="kpi-tile-label">Video Pose Pipeline</span>
              <span className="kpi-tile-value amber">
                {report.video_pipeline_status.pose_estimation_status}
              </span>
              <span className="kpi-tile-sub">
                Upload ready · {report.video_pipeline_status.offline_benchmark_samples} offline clips
              </span>
            </div>
          </div>

          <div className="two-col-grid">
            <section className="surface-card chart-card">
              <span className="section-overline">VERIFIED MODULE READINESS</span>
              <h3 style={{ margin: '6px 0 10px' }}>Completed vs. Pending</h3>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 9, fontSize: 11 }}>
                <div>
                  <span className="status-pill ready"><CheckCircle2 size={11} /> Completed</span>{' '}
                  Dashboard, 20-Player Directory, Performance Metrics, Streaming Parquet Telemetry &amp; GPS Track, Workload Analytics, Data Quality Audit, Video Upload &amp; Storage, Workload SHAP &amp; Model Comparison.
                </div>
                <div>
                  <span className="status-pill pending">Pending</span>{' '}
                  Live MediaPipe pose estimation worker on user-uploaded videos.
                </div>
                <div>
                  <span className="status-pill not-trained">Not Trained</span>{' '}
                  Supervised injury-risk classification &amp; injury SHAP (blocked on aligned injury labels).
                </div>
              </div>
            </section>

            <section className="surface-card chart-card">
              <span className="section-overline">SCIENTIFIC LIMITATIONS</span>
              <h3 style={{ margin: '6px 0 10px' }}>Explicit disclosure for submission</h3>
              <ul style={{ margin: 0, paddingLeft: 18, color: '#9ab0ca', fontSize: 10, lineHeight: 1.75 }}>
                {report.remaining_limitations.map((lim) => (
                  <li key={lim}>{lim}</li>
                ))}
              </ul>
            </section>
          </div>
        </>
      )}

      {loading && !report && <div className="loading-box">Compiling capstone report…</div>}
    </div>
  );
}
