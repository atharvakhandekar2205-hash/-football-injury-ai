import { useCallback, useEffect, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  Database,
  RefreshCw,
} from 'lucide-react';
import { apiFetch } from '../api/client';
import './Modules.css';

interface QualityReportResponse {
  dataset_root?: string;
  parquet_files_found: number;
  raw_rows_read: number;
  timestamp_level_rows: number;
  daily_player_records: number;
  players: number;
  date_min: string;
  date_max: string;
  gps_dropout_rows: number;
  gps_dropout_fraction: number;
  gps_quality_counts: Record<string, number>;
  file_errors: string[];
  notes: string[];
  dataset_info: {
    dataset_name: string;
    dataset_status: string;
    parquet_files_found: number;
    raw_rows_read: number;
    timestamp_level_rows: number;
    daily_player_records: number;
    players: number;
    date_min: string;
    date_max: string;
  };
  imu_statistics: {
    sample_audit: Record<string, number | string>;
    squad_mean_imu_magnitude: number | null;
    squad_mean_gyro_magnitude: number | null;
    squad_mean_inst_acc_impulse: number | null;
    mean_suspicious_acceleration_fraction: number | null;
  };
  preprocessing_status: Record<string, boolean>;
  injury_alignment_audit: {
    aligned_players_checked: number;
    total_overlapping_gps_injury_dates: number;
    conclusion: string;
  };
  player_quality_breakdown: Array<{
    player_id: string;
    player_name: string;
    recorded_days: number | null;
    active_period_days: number | null;
    missing_days: number | null;
    active_coverage_percentage: number | null;
    total_records: number | null;
    gps_missing_percentage: number | null;
    hr_percentage: number | null;
    maximum_speed: number | null;
  }>;
}

interface Props {
  searchQuery: string;
  onBack: () => void;
}

export function DataOperations({ searchQuery, onBack }: Props) {
  const [data, setData] = useState<QualityReportResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const loadQuality = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const res = await apiFetch<QualityReportResponse>('/api/capstone/quality');
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load dataset quality report');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadQuality();
  }, [loadQuality]);

  const qualityEntries = data
    ? [
        { label: 'Good', count: data.gps_quality_counts.Good ?? 0, color: '#b9f36b' },
        { label: 'Moderate', count: data.gps_quality_counts.Moderate ?? 0, color: '#58a6ff' },
        { label: 'Poor', count: data.gps_quality_counts.Poor ?? 0, color: '#ffbd66' },
        { label: 'Unknown (Dropout)', count: data.gps_quality_counts.Unknown ?? 0, color: '#ff6680' },
      ]
    : [];

  const totalSamples = qualityEntries.reduce((acc, item) => acc + item.count, 0) || 1;
  const q = searchQuery.trim().toLowerCase();
  const playerRows = (data?.player_quality_breakdown ?? []).filter(
    (r) => !q || r.player_name.toLowerCase().includes(q) || r.player_id.toLowerCase().includes(q),
  );

  return (
    <div className="page-content module-page">
      <div className="module-header">
        <div>
          <button className="back-button" onClick={onBack}>
            <ArrowLeft size={15} /> Back to overview
          </button>
          <div className="eyebrow">
            <span className="eyebrow-line" /> DATA OPERATIONS
          </div>
          <h1>
            Dataset quality &amp; <em>sensor audit</em>
          </h1>
          <p>
            Live audit of 1,837 GPS/IMU parquet files, dropout diagnostics, timestamp-level IMU
            statistics, preprocessing status, and injury label alignment.
          </p>
        </div>

        <button className="button-primary" onClick={() => void loadQuality()} disabled={loading}>
          <RefreshCw size={15} className={loading ? 'spin' : ''} />
          {loading ? 'Refreshing' : 'Refresh report'}
        </button>
      </div>

      {error && (
        <div className="api-error">
          <AlertTriangle size={17} />
          <div>
            <strong>Could not load dataset quality report</strong>
            <span>{error}</span>
          </div>
          <button onClick={() => void loadQuality()}>Retry</button>
        </div>
      )}

      {data && (
        <>
          <div className="kpi-grid-4">
            <div className="kpi-tile">
              <span className="kpi-tile-label">Raw Observations</span>
              <span className="kpi-tile-value lime">
                {(data.raw_rows_read / 1_000_000).toFixed(2)}M
              </span>
              <span className="kpi-tile-sub">
                {data.raw_rows_read.toLocaleString()} exact rows across {data.parquet_files_found} files
              </span>
            </div>
            <div className="kpi-tile">
              <span className="kpi-tile-label">Timestamp-Level Rows</span>
              <span className="kpi-tile-value blue">
                {(data.timestamp_level_rows / 1_000_000).toFixed(2)}M
              </span>
              <span className="kpi-tile-sub">After identical-timestamp averaging</span>
            </div>
            <div className="kpi-tile">
              <span className="kpi-tile-label">GPS Dropout Rate</span>
              <span className="kpi-tile-value red">
                {(data.gps_dropout_fraction * 100).toFixed(2)}%
              </span>
              <span className="kpi-tile-sub">
                {data.gps_dropout_rows.toLocaleString()} dropout samples
              </span>
            </div>
            <div className="kpi-tile">
              <span className="kpi-tile-label">Collection Window</span>
              <span className="kpi-tile-value">{data.players} players</span>
              <span className="kpi-tile-sub">
                {data.date_min} → {data.date_max}
              </span>
            </div>
          </div>

          <div className="two-col-grid">
            <section className="surface-card chart-card">
              <span className="section-overline">GPS RELIABILITY</span>
              <h3 style={{ margin: '6px 0 4px' }}>Signal quality distribution</h3>
              <p style={{ margin: 0, fontSize: 10, color: '#8295ae' }}>
                Distribution across {totalSamples.toLocaleString()} timestamp-level observations.
              </p>

              <div className="progress-stack" aria-label="GPS signal quality breakdown">
                {qualityEntries.map((item) => (
                  <div
                    key={item.label}
                    style={{
                      width: `${(item.count / totalSamples) * 100}%`,
                      background: item.color,
                    }}
                    title={`${item.label}: ${item.count.toLocaleString()}`}
                  />
                ))}
              </div>

              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Quality Tier</th>
                      <th>Observations</th>
                      <th>Share</th>
                    </tr>
                  </thead>
                  <tbody>
                    {qualityEntries.map((item) => (
                      <tr key={item.label}>
                        <td>
                          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 7 }}>
                            <i
                              style={{
                                width: 8,
                                height: 8,
                                borderRadius: 2,
                                background: item.color,
                                display: 'inline-block',
                              }}
                            />
                            {item.label}
                          </span>
                        </td>
                        <td>{item.count.toLocaleString()}</td>
                        <td>{((item.count / totalSamples) * 100).toFixed(2)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>

            <section className="surface-card chart-card">
              <span className="section-overline">IMU &amp; PREPROCESSING</span>
              <h3 style={{ margin: '6px 0 10px' }}>IMU sensor statistics &amp; pipeline status</h3>

              <div className="kpi-grid-3" style={{ marginBottom: 14 }}>
                <div className="kpi-tile">
                  <span className="kpi-tile-label">Sample Frequency</span>
                  <span className="kpi-tile-value lime">
                    {data.imu_statistics.sample_audit.estimated_frequency_hz ?? '10.0'} Hz
                  </span>
                  <span className="kpi-tile-sub">
                    {Number(data.imu_statistics.sample_audit.records ?? 0).toLocaleString()} audited IMU rows
                  </span>
                </div>
                <div className="kpi-tile">
                  <span className="kpi-tile-label">Mean IMU Mag</span>
                  <span className="kpi-tile-value">
                    {data.imu_statistics.squad_mean_imu_magnitude ?? '—'}
                  </span>
                  <span className="kpi-tile-sub">
                    Gyro: {data.imu_statistics.squad_mean_gyro_magnitude ?? '—'}
                  </span>
                </div>
                <div className="kpi-tile">
                  <span className="kpi-tile-label">Suspicious Accel</span>
                  <span className="kpi-tile-value amber">
                    {data.imu_statistics.mean_suspicious_acceleration_fraction != null
                      ? `${(data.imu_statistics.mean_suspicious_acceleration_fraction * 100).toFixed(1)}%`
                      : '—'}
                  </span>
                  <span className="kpi-tile-sub">QC flag only</span>
                </div>
              </div>

              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, marginBottom: 12 }}>
                {Object.entries(data.preprocessing_status).map(([key, ok]) => (
                  <span key={key} className={`status-pill ${ok ? 'ready' : 'pending'}`}>
                    <CheckCircle2 size={11} />
                    {key.replace(/_/g, ' ')}
                  </span>
                ))}
              </div>

              <div className="callout-banner info">
                <Database size={16} />
                <div>
                  <strong>Injury Alignment Audit ({data.injury_alignment_audit.total_overlapping_gps_injury_dates} overlapping dates)</strong>
                  {data.injury_alignment_audit.conclusion}
                </div>
              </div>
            </section>
          </div>

          <section className="surface-card chart-card">
            <span className="section-overline">PLAYER COMPLETENESS &amp; QUALITY</span>
            <h3 style={{ margin: '6px 0 4px' }}>
              Missing data &amp; sensor coverage across {playerRows.length} players
            </h3>
            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Player</th>
                    <th>Recorded Days</th>
                    <th>Active Period</th>
                    <th>Missing Days</th>
                    <th>Active Coverage</th>
                    <th>Total Raw Rows</th>
                    <th>GPS Missing %</th>
                    <th>Valid HR %</th>
                    <th>Max Speed (m/s)</th>
                  </tr>
                </thead>
                <tbody>
                  {playerRows.map((row) => (
                    <tr key={row.player_id}>
                      <td>
                        <strong>{row.player_id.slice(0, 8)}</strong>
                        <div style={{ fontSize: 9, color: '#6e829b' }}>{row.player_name}</div>
                      </td>
                      <td>{row.recorded_days ?? '—'}</td>
                      <td>{row.active_period_days ?? '—'} days</td>
                      <td>{row.missing_days ?? '—'}</td>
                      <td>
                        <span
                          className={`status-pill ${
                            (row.active_coverage_percentage ?? 0) >= 55
                              ? 'ready'
                              : (row.active_coverage_percentage ?? 0) >= 45
                                ? 'blue'
                                : 'amber'
                          }`}
                        >
                          {row.active_coverage_percentage ?? '—'}%
                        </span>
                      </td>
                      <td>{row.total_records?.toLocaleString() ?? '—'}</td>
                      <td>{row.gps_missing_percentage ?? '—'}%</td>
                      <td>{row.hr_percentage ?? '—'}%</td>
                      <td>{row.maximum_speed ?? '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <section className="surface-card chart-card">
            <span className="section-overline">QUALITY &amp; PROVENANCE NOTES</span>
            <h3 style={{ margin: '6px 0 10px' }}>Preprocessing methodology notes</h3>
            <ul style={{ margin: 0, paddingLeft: 18, color: '#9ab0ca', fontSize: 10, lineHeight: 1.8 }}>
              {data.notes.map((note) => (
                <li key={note}>{note}</li>
              ))}
            </ul>
          </section>
        </>
      )}

      {loading && !data && <div className="loading-box">Loading dataset quality report…</div>}
    </div>
  );
}
