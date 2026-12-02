import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  Database,
  RefreshCw,
  ShieldAlert,
  Activity,
  Search,
} from 'lucide-react';
import { apiFetch } from '../api/client';
import { InjuryPrediction } from './InjuryPrediction';
import './Modules.css';

interface AlignmentRecord {
  player_name: string;
  injury_records: number;
  unique_injury_dates: number;
  injury_dates_with_prior_gps: number;
  injury_dates_with_future_gps: number;
  injury_dates_with_same_day_gps: number;
  gps_recording_dates: number;
  first_gps_date: string;
  last_gps_date: string;
}

interface Player {
  player_name: string;
  short_label: string;
  recording_days: number;
  latest_session_date: string;
  risk_score: number | null;
  risk_level: string;
  prediction_available: boolean;
  features: {
    total_distance_m: number | null;
    high_speed_distance_m: number | null;
    sprint_distance_m: number | null;
    sprint_count: number | null;
    acute_7d_distance_m: number | null;
    chronic_28d_distance_m: number | null;
    acute_chronic_ratio: number | null;
    mean_imu_magnitude: number | null;
    gps_missing_percentage: number | null;
    hr_valid_percentage: number | null;
  };
}

interface RiskResponse {
  model_status: string;
  model_trained: boolean;
  predictions_available: boolean;
  clinical_prediction_supported: boolean;
  active_model: string;
  risk_distribution: {
    high: number | null;
    moderate: number | null;
    low: number | null;
  };
  alignment_audit: {
    aligned_players_checked: number;
    overlapping_injury_gps_dates: number;
    records: AlignmentRecord[];
    reason: string;
  };
  required_for_training: string[];
  players: Player[];
  disclaimer: string;
}

interface Props {
  searchQuery: string;
  onBack: () => void;
  onSelectPlayer?: (playerName: string) => void;
}

const number = (value: number | null | undefined, digits = 1) =>
  value == null || !Number.isFinite(value)
    ? '—'
    : value.toLocaleString(undefined, { maximumFractionDigits: digits });

export function RiskIntelligence({ searchQuery, onBack, onSelectPlayer }: Props) {
  const [data, setData] = useState<RiskResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [playerSearch, setPlayerSearch] = useState('');

  const loadRisk = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const response = await apiFetch<RiskResponse>('/api/capstone/risk');
      setData(response);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load risk intelligence');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadRisk();
  }, [loadRisk]);

  const filteredPlayers = useMemo(() => {
    const query = `${searchQuery} ${playerSearch}`.trim().toLowerCase();

    return (data?.players ?? []).filter(
      (player) =>
        !query ||
        player.player_name.toLowerCase().includes(query) ||
        player.short_label.toLowerCase().includes(query),
    );
  }, [data, searchQuery, playerSearch]);

  const average = (values: Array<number | null>) => {
    const valid = values.filter((v): v is number => v != null && Number.isFinite(v));
    return valid.length
      ? valid.reduce((sum, value) => sum + value, 0) / valid.length
      : null;
  };

  const avgGpsMissing = average(
    (data?.players ?? []).map((p) => p.features.gps_missing_percentage),
  );

  const avgImu = average(
    (data?.players ?? []).map((p) => p.features.mean_imu_magnitude),
  );

  const avgHr = average(
    (data?.players ?? []).map((p) => p.features.hr_valid_percentage),
  );

  return (
    <div className="page-content module-page">
      <div className="module-header">
        <div>
          <button className="back-button" onClick={onBack}>
            <ArrowLeft size={15} /> Back to overview
          </button>
          <div className="eyebrow">
            <span className="eyebrow-line" /> RISK INTELLIGENCE
          </div>
          <h1>
            Injury risk <em>architecture</em>
          </h1>
          <p>
            Real GPS/IMU workload features, injury-label alignment, and model-readiness
            monitoring. Clinical injury predictions remain disabled until validated training.
          </p>
        </div>

        <button className="button-primary" onClick={() => void loadRisk()} disabled={loading}>
          <RefreshCw size={15} className={loading ? 'spin' : ''} />
          {loading ? 'Checking' : 'Refresh data'}
        </button>
      </div>

      {error && (
        <div className="api-error">
          <AlertTriangle size={17} />
          <div>
            <strong>Risk intelligence API error</strong>
            <span>{error}</span>
          </div>
          <button onClick={() => void loadRisk()}>Retry</button>
        </div>
      )}

      {loading && !data && (
        <div className="loading-box">Loading actual GPS/IMU player features…</div>
      )}

      {data && (
        <>
          <div className="callout-banner danger">
            <ShieldAlert size={19} />
            <div>
              <strong>INJURY MODEL: {data.model_status}</strong>
              <div>{data.disclaimer}</div>
            </div>
          </div>

          <div className="kpi-grid-4">
            <div className="kpi-tile">
              <span className="kpi-tile-label">Injury Model</span>
              <span className="kpi-tile-value red">{data.model_status}</span>
              <span className="kpi-tile-sub">Inference disabled</span>
            </div>

            <div className="kpi-tile">
              <span className="kpi-tile-label">Aligned Injury-GPS Dates</span>
              <span className="kpi-tile-value amber">
                {data.alignment_audit.overlapping_injury_gps_dates}
              </span>
              <span className="kpi-tile-sub">
                {data.alignment_audit.aligned_players_checked} matched players audited
              </span>
            </div>

            <div className="kpi-tile">
              <span className="kpi-tile-label">Feature-Ready Players</span>
              <span className="kpi-tile-value lime">{data.players.length}</span>
              <span className="kpi-tile-sub">Actual GPS/IMU feature vectors</span>
            </div>

            <div className="kpi-tile">
              <span className="kpi-tile-label">Clinical Prediction</span>
              <span className="kpi-tile-value red">Disabled</span>
              <span className="kpi-tile-sub">No unvalidated injury scores</span>
            </div>
          </div>

          <section className="surface-card chart-card">
            <div className="card-heading">
              <div>
                <span className="section-overline">TELEMETRY QUALITY</span>
                <h3>GPS / IMU / Heart-rate data quality</h3>
                <p>Squad averages calculated from the actual player feature vectors.</p>
              </div>
              <Activity size={20} className="heading-muted-icon" />
            </div>

            <div className="kpi-grid-3">
              <div className="kpi-tile">
                <span className="kpi-tile-label">Mean IMU Magnitude</span>
                <span className="kpi-tile-value blue">{number(avgImu, 4)}</span>
                <span className="kpi-tile-sub">Mean recorded acceleration magnitude</span>
              </div>

              <div className="kpi-tile">
                <span className="kpi-tile-label">Mean GPS Missing</span>
                <span className="kpi-tile-value amber">
                  {avgGpsMissing == null ? '—' : `${number(avgGpsMissing, 2)}%`}
                </span>
                <span className="kpi-tile-sub">Average missing GPS percentage</span>
              </div>

              <div className="kpi-tile">
                <span className="kpi-tile-label">Mean Valid Heart Rate</span>
                <span className="kpi-tile-value lime">
                  {avgHr == null ? '—' : `${number(avgHr, 2)}%`}
                </span>
                <span className="kpi-tile-sub">Average valid HR coverage</span>
              </div>
            </div>
          </section>

          <div className="two-col-grid">
            <section className="surface-card chart-card">
              <span className="section-overline">INJURY LABEL ALIGNMENT AUDIT</span>
              <h3 style={{ margin: '6px 0 8px' }}>Why the injury model is NOT TRAINED</h3>
              <p style={{ margin: 0, fontSize: 11, color: '#9cb0c9', lineHeight: 1.8 }}>
                {data.alignment_audit.reason}
              </p>
              <div style={{ marginTop: 14 }}>
                <span className="status-pill not-trained">
                  {data.alignment_audit.overlapping_injury_gps_dates} OVERLAPPING DATES
                </span>
              </div>
            </section>

            <section className="surface-card chart-card">
              <span className="section-overline">MODEL VALIDATION GATE</span>
              <h3 style={{ margin: '6px 0 8px' }}>Requirements before predictions</h3>
              <ul style={{ margin: 0, paddingLeft: 18, color: '#9cb0c9', fontSize: 11, lineHeight: 1.9 }}>
                {data.required_for_training.map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            </section>
          </div>

          <section className="surface-card chart-card">
            <div className="card-heading">
              <div>
                <span className="section-overline">PLAYER-LEVEL ALIGNMENT</span>
                <h3>Injury records vs GPS recording coverage</h3>
                <p>Detailed audit of the three players with matched injury records.</p>
              </div>
              <Database size={19} className="heading-muted-icon" />
            </div>

            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Player</th>
                    <th>Injury Records</th>
                    <th>Unique Injury Dates</th>
                    <th>Prior GPS</th>
                    <th>Same-Day GPS</th>
                    <th>Future GPS</th>
                    <th>GPS Recording Days</th>
                    <th>GPS Date Range</th>
                  </tr>
                </thead>
                <tbody>
                  {data.alignment_audit.records.map((record) => (
                    <tr key={record.player_name}>
                      <td><strong>{record.player_name.slice(7, 15)}</strong></td>
                      <td>{record.injury_records}</td>
                      <td>{record.unique_injury_dates}</td>
                      <td>{record.injury_dates_with_prior_gps}</td>
                      <td>{record.injury_dates_with_same_day_gps}</td>
                      <td>{record.injury_dates_with_future_gps}</td>
                      <td>{record.gps_recording_dates}</td>
                      <td>{record.first_gps_date} – {record.last_gps_date}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          <section className="surface-card chart-card">
            <div className="card-heading">
              <div>
                <span className="section-overline">ACTUAL GPS / IMU PLAYER FEATURES</span>
                <h3>Player telemetry dashboard ({filteredPlayers.length} players)</h3>
                <p>
                  Workload measurements only. Risk scores remain null because no validated
                  injury model exists.
                </p>
              </div>
              <Database size={19} className="heading-muted-icon" />
            </div>

            <div style={{ margin: '14px 0', display: 'flex', alignItems: 'center', gap: 9 }}>
              <Search size={16} color="#8295ae" />
              <input
                className="input-dark"
                style={{ width: '100%', maxWidth: 360 }}
                placeholder="Search player name or ID..."
                value={playerSearch}
                onChange={(e) => setPlayerSearch(e.target.value)}
              />
            </div>

            {filteredPlayers.length === 0 ? (
              <div className="empty-state-box">No matching players found.</div>
            ) : (
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Player</th>
                      <th>Model Status</th>
                      <th>Latest Date</th>
                      <th>Recording Days</th>
                      <th>Distance (m)</th>
                      <th>HSR (m)</th>
                      <th>Sprint Count</th>
                      <th>Acute 7d (m)</th>
                      <th>Chronic 28d (m)</th>
                      <th>ACWR Proxy</th>
                      <th>IMU Magnitude</th>
                      <th>GPS Missing %</th>
                      <th>Valid HR %</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredPlayers.map((player) => (
                      <tr
                        key={player.player_name}
                        onClick={() => onSelectPlayer?.(player.player_name)}
                        style={{ cursor: onSelectPlayer ? 'pointer' : 'default' }}
                      >
                        <td>
                          <strong>{player.short_label}</strong>
                          <div style={{ fontSize: 9, color: '#6e829b' }}>
                            {player.player_name}
                          </div>
                        </td>
                        <td>
                          <span className="status-pill not-trained">
                            {player.risk_level}
                          </span>
                        </td>
                        <td>{player.latest_session_date}</td>
                        <td>{player.recording_days}</td>
                        <td>{number(player.features.total_distance_m)}</td>
                        <td>{number(player.features.high_speed_distance_m)}</td>
                        <td>{player.features.sprint_count ?? '—'}</td>
                        <td>{number(player.features.acute_7d_distance_m)}</td>
                        <td>{number(player.features.chronic_28d_distance_m)}</td>
                        <td>{number(player.features.acute_chronic_ratio, 3)}</td>
                        <td>{number(player.features.mean_imu_magnitude, 4)}</td>
                        <td>{number(player.features.gps_missing_percentage, 2)}%</td>
                        <td>{number(player.features.hr_valid_percentage, 2)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </>
      )}

      <InjuryPrediction />
    </div>
  );
}
