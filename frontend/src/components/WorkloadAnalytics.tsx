import { useCallback, useEffect, useState } from 'react';
import { AlertTriangle, ArrowLeft, Info, RefreshCw } from 'lucide-react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  apiFetch,
  type PlayerRecord,
  type WorkloadAnalyticsResponse,
} from '../api/client';
import './Modules.css';

interface PlayersResponse {
  players: PlayerRecord[];
}

interface PerformanceResponse {
  squad_totals: {
    players_tracked: number;
    sessions_recorded: number;
    total_distance_km: number;
    mean_session_distance_m: number;
    total_high_speed_distance_km: number;
    total_sprint_distance_km: number;
    total_sprint_count: number | null;
    squad_mean_speed_m_s: number;
    squad_max_speed_m_s: number;
    squad_mean_heart_rate_valid_only: number | null;
    hr_valid_session_count: number;
    hr_valid_session_percent: number;
  };
}

interface Props {
  onBack: () => void;
}

export function WorkloadAnalytics({ onBack }: Props) {
  const [granularity, setGranularity] = useState<'weekly' | 'daily'>('weekly');
  const [allPlayers, setAllPlayers] = useState<PlayerRecord[]>([]);
  const [selectedPlayers, setSelectedPlayers] = useState<string[]>([]);
  const [dateFrom, setDateFrom] = useState('');
  const [dateTo, setDateTo] = useState('');

  const [analytics, setAnalytics] = useState<WorkloadAnalyticsResponse | null>(null);
  const [perf, setPerf] = useState<PerformanceResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    void apiFetch<PlayersResponse>('/api/capstone/players')
      .then((res) => setAllPlayers(res.players))
      .catch(() => {
        // handled by main analytics fetch
      });
  }, []);

  const loadAnalytics = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const params = new URLSearchParams();
      if (selectedPlayers.length > 0) params.set('players', selectedPlayers.join(','));
      if (dateFrom) params.set('date_from', dateFrom);
      if (dateTo) params.set('date_to', dateTo);
      const qs = params.toString() ? `?${params.toString()}` : '';
      const [wa, pf] = await Promise.all([
        apiFetch<WorkloadAnalyticsResponse>(`/api/capstone/workload/analytics${qs}`),
        apiFetch<PerformanceResponse>('/api/capstone/performance'),
      ]);
      setAnalytics(wa);
      setPerf(pf);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load workload analytics');
    } finally {
      setLoading(false);
    }
  }, [dateFrom, dateTo, selectedPlayers]);

  useEffect(() => {
    void loadAnalytics();
  }, [loadAnalytics]);

  const togglePlayer = (playerName: string) => {
    setSelectedPlayers((prev) =>
      prev.includes(playerName)
        ? prev.filter((p) => p !== playerName)
        : prev.length >= 6
          ? prev
          : [...prev, playerName],
    );
  };

  const seriesData =
    granularity === 'weekly'
      ? (analytics?.weekly_summary ?? []).map((w) => ({
          label: w.week,
          distance: w.total_distance_km,
          sprints: w.total_sprint_count,
        }))
      : (analytics?.daily_summary ?? []).map((d) => ({
          label: d.date,
          distance: d.mean_distance_m,
          sprints: d.total_sprint_count,
        }));

  return (
    <div className="page-content module-page">
      <div className="module-header">
        <div>
          <button className="back-button" onClick={onBack}>
            <ArrowLeft size={15} /> Back to overview
          </button>
          <div className="eyebrow">
            <span className="eyebrow-line" /> PERFORMANCE &amp; WORKLOAD ANALYTICS
          </div>
          <h1>
            Workload <em>analytics</em>
          </h1>
          <p>
            Daily and weekly movement summaries, distance &amp; sprint trends, and multi-player
            comparisons derived from GPS/IMU telemetry.
          </p>
        </div>

        <div className="module-actions">
          <button
            className={`button-secondary ${granularity === 'weekly' ? 'active' : ''}`}
            onClick={() => setGranularity('weekly')}
          >
            Weekly summary
          </button>
          <button
            className={`button-secondary ${granularity === 'daily' ? 'active' : ''}`}
            onClick={() => setGranularity('daily')}
          >
            Daily summary
          </button>
          <button className="button-primary" onClick={() => void loadAnalytics()} disabled={loading}>
            <RefreshCw size={15} className={loading ? 'spin' : ''} />
            Refresh
          </button>
        </div>
      </div>

      <div className="callout-banner info">
        <Info size={18} />
        <div>
          <strong>Methodology: GPS-Derived Workload Proxies vs. Validated Training Load</strong>
          {analytics?.methodology_note ??
            'GPS distance, provisional speed zones, and rolling ratios are external workload proxies, not clinically validated internal load or injury measurements.'}
          {analytics && (
            <div className="proxy-distinction-grid">
              <div className="proxy-box">
                <h4>Available GPS/IMU External Proxies</h4>
                <ul>
                  {analytics.proxy_vs_validated.gps_derived_proxies.map((item) => (
                    <li key={item}>{item}</li>
                  ))}
                </ul>
              </div>
              <div className="proxy-box">
                <h4>Not Present in Dataset (Requires Clinical Validation)</h4>
                <ul>
                  {analytics.proxy_vs_validated.validated_clinical_measurements_missing.map((item) => (
                    <li key={item}>{item}</li>
                  ))}
                </ul>
              </div>
            </div>
          )}
        </div>
      </div>

      {perf && (
        <div className="kpi-grid-4">
          <div className="kpi-tile">
            <span className="kpi-tile-label">Squad Total Distance</span>
            <span className="kpi-tile-value lime">
              {perf.squad_totals.total_distance_km.toLocaleString()} km
            </span>
            <span className="kpi-tile-sub">
              Mean {perf.squad_totals.mean_session_distance_m.toLocaleString()} m / session
            </span>
          </div>
          <div className="kpi-tile">
            <span className="kpi-tile-label">High-Speed Running (&ge;5.5 m/s)</span>
            <span className="kpi-tile-value blue">
              {perf.squad_totals.total_high_speed_distance_km.toLocaleString()} km
            </span>
            <span className="kpi-tile-sub">Provisional HSR cutoff</span>
          </div>
          <div className="kpi-tile">
            <span className="kpi-tile-label">Sprints (&ge;7.0 m/s, &ge;1s)</span>
            <span className="kpi-tile-value amber">
              {perf.squad_totals.total_sprint_count?.toLocaleString() ?? '—'}
            </span>
            <span className="kpi-tile-sub">
              {perf.squad_totals.total_sprint_distance_km} km total sprint distance
            </span>
          </div>
          <div className="kpi-tile">
            <span className="kpi-tile-label">Speed &amp; Valid HR</span>
            <span className="kpi-tile-value">
              {perf.squad_totals.squad_max_speed_m_s} m/s peak
            </span>
            <span className="kpi-tile-sub">
              Mean {perf.squad_totals.squad_mean_speed_m_s} m/s · HR{' '}
              {perf.squad_totals.squad_mean_heart_rate_valid_only ?? '—'} bpm (
              {perf.squad_totals.hr_valid_session_percent}% sessions)
            </span>
          </div>
        </div>
      )}

      <section className="surface-card filter-toolbar">
        <span className="section-overline" style={{ marginRight: 6 }}>
          DATE FILTER:
        </span>
        <input
          type="date"
          className="input-dark"
          value={dateFrom}
          min="2020-06-01"
          max="2020-12-13"
          onChange={(e) => setDateFrom(e.target.value)}
          aria-label="Date from"
        />
        <span style={{ color: '#6f829c', fontSize: 10 }}>to</span>
        <input
          type="date"
          className="input-dark"
          value={dateTo}
          min="2020-06-01"
          max="2020-12-13"
          onChange={(e) => setDateTo(e.target.value)}
          aria-label="Date to"
        />
        {(dateFrom || dateTo || selectedPlayers.length > 0) && (
          <button
            className="button-secondary"
            onClick={() => {
              setDateFrom('');
              setDateTo('');
              setSelectedPlayers([]);
            }}
          >
            Reset filters (all 20 players)
          </button>
        )}

        <div style={{ width: '100%' }}>
          <span className="section-overline">
            COMPARE SPECIFIC PLAYERS ({selectedPlayers.length === 0 ? 'All 20 selected' : `${selectedPlayers.length} selected, max 6`}):
          </span>
          <div className="chip-group">
            {allPlayers.map((p) => (
              <button
                key={p.player_name}
                className={`player-chip ${selectedPlayers.includes(p.player_name) ? 'selected' : ''}`}
                onClick={() => togglePlayer(p.player_name)}
              >
                {p.short_label}
              </button>
            ))}
          </div>
        </div>
      </section>

      {error && (
        <div className="api-error">
          <AlertTriangle size={17} />
          <div>
            <strong>Could not load workload analytics</strong>
            <span>{error}</span>
          </div>
          <button onClick={() => void loadAnalytics()}>Retry</button>
        </div>
      )}

      {loading && !analytics ? (
        <div className="loading-box">Aggregating workload trends…</div>
      ) : analytics && seriesData.length === 0 ? (
        <div className="surface-card empty-state-box">
          No workload sessions found for the selected date range / players.
        </div>
      ) : analytics ? (
        <>
          <div className="two-col-grid">
            <section className="surface-card chart-card">
              <span className="section-overline">DISTANCE TREND ({granularity.toUpperCase()})</span>
              <h3 style={{ margin: '6px 0 4px' }}>
                {granularity === 'weekly' ? 'Weekly total GPS distance (km)' : 'Daily mean GPS distance (m)'}
              </h3>
              <div className="chart-container">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={seriesData}>
                    <defs>
                      <linearGradient id="distTrendFill" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="0%" stopColor="#58a6ff" stopOpacity={0.35} />
                        <stop offset="100%" stopColor="#58a6ff" stopOpacity={0.02} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid stroke="#223247" strokeDasharray="3 5" vertical={false} />
                    <XAxis
                      dataKey="label"
                      tick={{ fill: '#7589a3', fontSize: 9 }}
                      minTickGap={22}
                    />
                    <YAxis tick={{ fill: '#7589a3', fontSize: 9 }} />
                    <Tooltip
                      contentStyle={{
                        background: '#0e1929',
                        border: '1px solid rgba(153,176,207,0.2)',
                        borderRadius: 9,
                        fontSize: 11,
                      }}
                    />
                    <Area
                      type="monotone"
                      dataKey="distance"
                      name={granularity === 'weekly' ? 'Total Distance (km)' : 'Mean Distance (m)'}
                      stroke="#58a6ff"
                      fill="url(#distTrendFill)"
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </section>

            <section className="surface-card chart-card">
              <span className="section-overline">SPRINT &amp; HSR TREND ({granularity.toUpperCase()})</span>
              <h3 style={{ margin: '6px 0 4px' }}>
                Sustained sprint bouts (&ge;7.0 m/s, &ge;1s)
              </h3>
              <div className="chart-container">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={seriesData}>
                    <CartesianGrid stroke="#223247" strokeDasharray="3 5" vertical={false} />
                    <XAxis
                      dataKey="label"
                      tick={{ fill: '#7589a3', fontSize: 9 }}
                      minTickGap={22}
                    />
                    <YAxis tick={{ fill: '#7589a3', fontSize: 9 }} />
                    <Tooltip
                      contentStyle={{
                        background: '#0e1929',
                        border: '1px solid rgba(153,176,207,0.2)',
                        borderRadius: 9,
                        fontSize: 11,
                      }}
                    />
                    <Bar
                      dataKey="sprints"
                      name="Sprint Bouts (>=1s)"
                      fill="#b9f36b"
                      radius={[4, 4, 0, 0]}
                    />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </section>
          </div>

          <section className="surface-card chart-card">
            <span className="section-overline">PLAYER COMPARISON</span>
            <h3 style={{ margin: '6px 0 4px' }}>
              GPS/IMU workload proxy comparison ({analytics.player_comparison.length} players)
            </h3>

            <div className="chart-container" style={{ height: 240 }}>
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={analytics.player_comparison}>
                  <CartesianGrid stroke="#223247" strokeDasharray="3 5" vertical={false} />
                  <XAxis dataKey="short_label" tick={{ fill: '#7589a3', fontSize: 9 }} interval={0} angle={-22} textAnchor="end" height={58} />
                  <YAxis tick={{ fill: '#7589a3', fontSize: 9 }} />
                  <Tooltip
                    contentStyle={{
                      background: '#0e1929',
                      border: '1px solid rgba(153,176,207,0.2)',
                      borderRadius: 9,
                      fontSize: 11,
                    }}
                  />
                  <Bar dataKey="mean_daily_distance_m" name="Mean Daily Dist (m)" fill="#58a6ff" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="data-table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Player</th>
                    <th>Sessions</th>
                    <th>Total Distance</th>
                    <th>Mean Daily Dist</th>
                    <th>HSR (&ge;5.5)</th>
                    <th>Sprint Dist / Count</th>
                    <th>Avg / Max Speed</th>
                    <th>Ext. ACWR Proxy</th>
                  </tr>
                </thead>
                <tbody>
                  {analytics.player_comparison.map((row) => (
                    <tr key={row.player_name}>
                      <td>
                        <strong>{row.short_label}</strong>
                      </td>
                      <td>{row.sessions}</td>
                      <td>{row.total_distance_km ?? '—'} km</td>
                      <td>{row.mean_daily_distance_m?.toLocaleString() ?? '—'} m</td>
                      <td>{row.total_hsr_m?.toLocaleString() ?? '—'} m</td>
                      <td>
                        {row.total_sprint_m?.toLocaleString() ?? '—'} m ({row.total_sprint_count ?? '—'})
                      </td>
                      <td>
                        {row.mean_speed_m_s ?? '—'} / {row.max_speed_m_s ?? '—'} m/s
                      </td>
                      <td>{row.latest_acwr_proxy?.toFixed(2) ?? '—'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      ) : null}
    </div>
  );
}
