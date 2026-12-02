import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowLeft,
  CalendarDays,
  Gauge,
  HeartPulse,
  RefreshCw,
  Search,
  Users,
  Zap,
} from 'lucide-react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts';
import {
  apiFetch,
  type PlayerRecord,
  type PlayerSessionRow,
  type PlayerWeeklySummary,
  type TelemetryResponse,
} from '../api/client';
import './PlayerDirectory.css';
import './Modules.css';

interface PlayersResponse {
  players: PlayerRecord[];
  count: number;
  total_squad_players: number;
  methodology_note: string;
}

interface PlayerDetailResponse {
  profile: PlayerRecord;
  weekly_summary: PlayerWeeklySummary[];
  sessions: PlayerSessionRow[];
  session_count: number;
  methodology_note: string;
}

interface Props {
  searchQuery: string;
  onBack: () => void;
}

export function PlayerDirectory({ searchQuery, onBack }: Props) {
  const [players, setPlayers] = useState<PlayerRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const [localSearch, setLocalSearch] = useState('');
  const [availability, setAvailability] = useState('all');
  const [sortBy, setSortBy] = useState('recording_days');

  const [selectedName, setSelectedName] = useState<string | null>(null);
  const [detail, setDetail] = useState<PlayerDetailResponse | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState('');

  const [telemetry, setTelemetry] = useState<TelemetryResponse | null>(null);
  const [telemetryLoading, setTelemetryLoading] = useState(false);
  const [telemetryError, setTelemetryError] = useState('');

  const effectiveSearch = (localSearch || searchQuery).trim();

  const fetchPlayers = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const params = new URLSearchParams();
      if (effectiveSearch) params.set('search', effectiveSearch);
      if (availability !== 'all') params.set('availability', availability);
      params.set('sort_by', sortBy);
      params.set('order', 'desc');
      const data = await apiFetch<PlayersResponse>(`/api/capstone/players?${params.toString()}`);
      setPlayers(data.players);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load players');
    } finally {
      setLoading(false);
    }
  }, [availability, effectiveSearch, sortBy]);

  useEffect(() => {
    void fetchPlayers();
  }, [fetchPlayers]);

  const openPlayerProfile = useCallback(async (playerName: string) => {
    setSelectedName(playerName);
    setDetail(null);
    setDetailError('');
    setTelemetry(null);
    setTelemetryError('');
    setDetailLoading(true);
    try {
      const data = await apiFetch<PlayerDetailResponse>(
        `/api/capstone/players/${encodeURIComponent(playerName)}`,
      );
      setDetail(data);
    } catch (err) {
      setDetailError(err instanceof Error ? err.message : 'Unable to load player profile');
    } finally {
      setDetailLoading(false);
    }
  }, []);

  const inspectTelemetry = useCallback(async (playerName: string, date: string) => {
    setTelemetryLoading(true);
    setTelemetryError('');
    try {
      const data = await apiFetch<TelemetryResponse>(
        `/api/capstone/players/${encodeURIComponent(playerName)}/sessions/${encodeURIComponent(date)}/telemetry?bin_seconds=15`,
      );
      setTelemetry(data);
    } catch (err) {
      setTelemetryError(err instanceof Error ? err.message : 'Unable to stream parquet telemetry');
    } finally {
      setTelemetryLoading(false);
    }
  }, []);

  const squadStats = useMemo(() => {
    if (players.length === 0) {
      return { avgCoverage: null, totalSprints: 0, maxSpeed: null };
    }
    const avgCov =
      players.reduce((s, p) => s + (p.active_coverage_percentage ?? 0), 0) / players.length;
    const totalSprints = players.reduce((s, p) => s + (p.sprint_count ?? 0), 0);
    const maxSpeed = Math.max(...players.map((p) => p.max_speed_m_s ?? 0));
    return {
      avgCoverage: avgCov.toFixed(1),
      totalSprints,
      maxSpeed: maxSpeed > 0 ? maxSpeed.toFixed(2) : null,
    };
  }, [players]);

  if (selectedName) {
    const profile = detail?.profile;
    return (
      <div className="page-content module-page">
        <div className="module-header">
          <div>
            <button className="back-button" onClick={() => setSelectedName(null)}>
              <ArrowLeft size={15} /> Back to player directory
            </button>
            <div className="eyebrow">
              <span className="eyebrow-line" /> PLAYER PROFILE &amp; PERFORMANCE
            </div>
            <h1>
              {profile ? profile.short_label : selectedName} <em>metrics</em>
            </h1>
            <p>{selectedName} · Full GPS/IMU longitudinal recording profile and session metrics.</p>
          </div>
          <button
            className="button-secondary"
            onClick={() => void openPlayerProfile(selectedName)}
            disabled={detailLoading}
          >
            <RefreshCw size={14} className={detailLoading ? 'spin' : ''} /> Refresh profile
          </button>
        </div>

        {detailError && (
          <div className="api-error">
            <AlertTriangle size={17} />
            <div>
              <strong>Could not load player profile</strong>
              <span>{detailError}</span>
            </div>
            <button onClick={() => void openPlayerProfile(selectedName)}>Retry</button>
          </div>
        )}

        {detailLoading && !detail && <div className="loading-box">Loading player profile…</div>}

        {detail && profile && (
          <>
            <div className="kpi-grid-4">
              <div className="kpi-tile">
                <span className="kpi-tile-label">Recording Availability</span>
                <span className="kpi-tile-value lime">
                  {profile.active_coverage_percentage ?? '—'}%
                </span>
                <span className="kpi-tile-sub">
                  {profile.recording_days} recorded / {profile.active_period_days ?? '—'} active days (
                  {profile.missing_days ?? '—'} missing)
                </span>
              </div>
              <div className="kpi-tile">
                <span className="kpi-tile-label">Total &amp; Mean Distance</span>
                <span className="kpi-tile-value blue">
                  {profile.total_distance_m != null
                    ? `${(profile.total_distance_m / 1000).toFixed(1)} km`
                    : '—'}
                </span>
                <span className="kpi-tile-sub">
                  Mean {profile.mean_daily_distance_m?.toLocaleString() ?? '—'} m / day
                </span>
              </div>
              <div className="kpi-tile">
                <span className="kpi-tile-label">Speed &amp; Sprint Output</span>
                <span className="kpi-tile-value">
                  {profile.max_speed_m_s ?? '—'} m/s max
                </span>
                <span className="kpi-tile-sub">
                  Mean {profile.mean_speed_m_s ?? '—'} m/s · {profile.sprint_count ?? 0} sprints (
                  {profile.sprint_days} sprint days)
                </span>
              </div>
              <div className="kpi-tile">
                <span className="kpi-tile-label">Heart Rate Coverage</span>
                <span className="kpi-tile-value amber">
                  {profile.mean_heart_rate != null ? `${profile.mean_heart_rate} bpm` : 'No valid HR'}
                </span>
                <span className="kpi-tile-sub">
                  {profile.hr_valid_days} valid HR days ({profile.hr_valid_percentage ?? 0}% rows)
                </span>
              </div>
            </div>

            <div className="kpi-grid-4">
              <div className="kpi-tile">
                <span className="kpi-tile-label">High-Speed Running (&ge;5.5 m/s)</span>
                <span className="kpi-tile-value">
                  {profile.high_speed_distance_m != null
                    ? `${(profile.high_speed_distance_m / 1000).toFixed(2)} km`
                    : '—'}
                </span>
                <span className="kpi-tile-sub">Provisional speed threshold</span>
              </div>
              <div className="kpi-tile">
                <span className="kpi-tile-label">Sprint Distance (&ge;7.0 m/s)</span>
                <span className="kpi-tile-value">
                  {profile.sprint_distance_m != null
                    ? `${profile.sprint_distance_m.toLocaleString()} m`
                    : '—'}
                </span>
                <span className="kpi-tile-sub">
                  {profile.sprint_entries ?? 0} total entries &ge;7.0 m/s
                </span>
              </div>
              <div className="kpi-tile">
                <span className="kpi-tile-label">Latest 7d / 28d Ratio</span>
                <span className="kpi-tile-value">
                  {profile.latest_acwr != null ? profile.latest_acwr.toFixed(2) : '—'}
                </span>
                <span className="kpi-tile-sub">
                  External GPS proxy on {profile.latest_session_date}
                </span>
              </div>
              <div className="kpi-tile">
                <span className="kpi-tile-label">GPS Missing Rate</span>
                <span className="kpi-tile-value">
                  {profile.gps_missing_percentage ?? '—'}%
                </span>
                <span className="kpi-tile-sub">
                  {profile.total_observations.toLocaleString()} total samples
                </span>
              </div>
            </div>

            <div className="two-col-grid">
              <section className="surface-card chart-card">
                <span className="section-overline">SESSION DISTANCE TREND</span>
                <h3 style={{ margin: '6px 0 4px' }}>Daily GPS distance (m)</h3>
                <div className="chart-container">
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={detail.sessions}>
                      <defs>
                        <linearGradient id="playerDistFill" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="0%" stopColor="#b9f36b" stopOpacity={0.35} />
                          <stop offset="100%" stopColor="#b9f36b" stopOpacity={0.02} />
                        </linearGradient>
                      </defs>
                      <CartesianGrid stroke="#223247" strokeDasharray="3 5" vertical={false} />
                      <XAxis dataKey="date" tick={{ fill: '#7589a3', fontSize: 9 }} minTickGap={25} />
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
                        dataKey="total_distance_m"
                        name="Distance (m)"
                        stroke="#b9f36b"
                        fill="url(#playerDistFill)"
                      />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              </section>

              <section className="surface-card chart-card">
                <span className="section-overline">WEEKLY EXPOSURE</span>
                <h3 style={{ margin: '6px 0 4px' }}>Weekly HSR &amp; sprint bouts</h3>
                <div className="chart-container">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={detail.weekly_summary}>
                      <CartesianGrid stroke="#223247" strokeDasharray="3 5" vertical={false} />
                      <XAxis dataKey="week" tick={{ fill: '#7589a3', fontSize: 9 }} minTickGap={20} />
                      <YAxis tick={{ fill: '#7589a3', fontSize: 9 }} />
                      <Tooltip
                        contentStyle={{
                          background: '#0e1929',
                          border: '1px solid rgba(153,176,207,0.2)',
                          borderRadius: 9,
                          fontSize: 11,
                        }}
                      />
                      <Bar dataKey="high_speed_distance_m" name="HSR (m)" fill="#58a6ff" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="sprint_distance_m" name="Sprint Dist (m)" fill="#ffbd66" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </section>
            </div>

            {telemetryError && (
              <div className="api-error">
                <AlertTriangle size={17} />
                <div>
                  <strong>Telemetry stream error</strong>
                  <span>{telemetryError}</span>
                </div>
              </div>
            )}

            {(telemetryLoading || telemetry) && (
              <section className="surface-card chart-card">
                <div className="card-heading">
                  <div>
                    <span className="section-overline">STREAMING PARQUET INSPECTOR</span>
                    <h3>
                      {telemetry
                        ? `Session ${telemetry.date} (${telemetry.raw_rows.toLocaleString()} raw rows → ${telemetry.points} bins @ ${telemetry.bin_seconds}s)`
                        : 'Streaming raw parquet session…'}
                    </h3>
                  </div>
                </div>
                {telemetryLoading ? (
                  <div className="loading-box">Streaming single parquet file in batches…</div>
                ) : telemetry ? (
                  <div className="two-col-grid">
                    <div className="chart-container">
                      <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={telemetry.telemetry}>
                          <CartesianGrid stroke="#223247" strokeDasharray="3 5" vertical={false} />
                          <XAxis dataKey="time" tick={{ fill: '#7589a3', fontSize: 9 }} minTickGap={25} />
                          <YAxis tick={{ fill: '#7589a3', fontSize: 9 }} />
                          <Tooltip
                            contentStyle={{
                              background: '#0e1929',
                              border: '1px solid rgba(153,176,207,0.2)',
                              borderRadius: 9,
                              fontSize: 11,
                            }}
                          />
                          <Line
                            type="monotone"
                            dataKey="max_speed_m_s"
                            name="Max speed (m/s)"
                            stroke="#ffbd66"
                            dot={false}
                          />
                          <Line
                            type="monotone"
                            dataKey="mean_speed_m_s"
                            name="Mean speed (m/s)"
                            stroke="#58a6ff"
                            dot={false}
                          />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>

                    <div className="chart-container">
                      {telemetry.gps_track && telemetry.gps_track.length > 0 ? (
                        <ResponsiveContainer width="100%" height="100%">
                          <ScatterChart margin={{ top: 10, right: 16, bottom: 10, left: 6 }}>
                            <CartesianGrid stroke="#223247" strokeDasharray="3 5" />
                            <XAxis
                              type="number"
                              dataKey="lon"
                              name="Longitude"
                              domain={['auto', 'auto']}
                              tick={{ fill: '#7589a3', fontSize: 9 }}
                              tickFormatter={(v: number) => v.toFixed(4)}
                            />
                            <YAxis
                              type="number"
                              dataKey="lat"
                              name="Latitude"
                              domain={['auto', 'auto']}
                              tick={{ fill: '#7589a3', fontSize: 9 }}
                              tickFormatter={(v: number) => v.toFixed(4)}
                            />
                            <ZAxis type="number" dataKey="speed" range={[25, 110]} name="Speed (m/s)" />
                            <Tooltip
                              cursor={{ strokeDasharray: '3 3' }}
                              contentStyle={{
                                background: '#0e1929',
                                border: '1px solid rgba(153,176,207,0.2)',
                                borderRadius: 9,
                                fontSize: 11,
                              }}
                            />
                            <Scatter
                              name="GPS Track (Lat/Lon)"
                              data={telemetry.gps_track}
                              fill="#b9f36b"
                            />
                          </ScatterChart>
                        </ResponsiveContainer>
                      ) : (
                        <div className="empty-state-box">
                          No valid non-zero GPS coordinates in this session file.
                        </div>
                      )}
                    </div>
                  </div>
                ) : null}
              </section>
            )}

            <section className="surface-card chart-card">
              <span className="section-overline">DAILY SESSIONS ({detail.session_count})</span>
              <h3 style={{ margin: '6px 0 4px' }}>Session log &amp; raw parquet inspection</h3>
              <div className="data-table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Date</th>
                      <th>Duration</th>
                      <th>Distance</th>
                      <th>HSR (&ge;5.5)</th>
                      <th>Sprint Dist</th>
                      <th>Sprints (&ge;1s)</th>
                      <th>Mean / Max Speed</th>
                      <th>Valid HR</th>
                      <th>GPS Dropout</th>
                      <th>Raw Parquet</th>
                    </tr>
                  </thead>
                  <tbody>
                    {[...detail.sessions].reverse().map((s) => (
                      <tr key={s.date}>
                        <td>{s.date}</td>
                        <td>{s.session_duration_min?.toFixed(1) ?? '—'} min</td>
                        <td>{s.total_distance_m?.toLocaleString(undefined, { maximumFractionDigits: 0 }) ?? '—'} m</td>
                        <td>{s.high_speed_distance_m?.toFixed(1) ?? '—'} m</td>
                        <td>{s.sprint_distance_m?.toFixed(1) ?? '—'} m</td>
                        <td>{s.sprint_count ?? '—'}</td>
                        <td>
                          {s.mean_speed_m_s?.toFixed(2) ?? '—'} / {s.max_speed_m_s?.toFixed(2) ?? '—'} m/s
                        </td>
                        <td>
                          {s.heart_rate_valid_fraction && s.heart_rate_valid_fraction > 0 && s.mean_heart_rate
                            ? `${s.mean_heart_rate.toFixed(0)} bpm`
                            : '—'}
                        </td>
                        <td>
                          {s.gps_dropout_fraction != null
                            ? `${(s.gps_dropout_fraction * 100).toFixed(1)}%`
                            : '—'}
                        </td>
                        <td>
                          <button
                            className="button-secondary"
                            onClick={() => void inspectTelemetry(profile.player_name, s.date)}
                          >
                            Stream telemetry
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          </>
        )}
      </div>
    );
  }

  return (
    <div className="page-content player-directory">
      <div className="player-page-heading">
        <div>
          <button className="back-button" onClick={onBack}>
            <ArrowLeft size={15} /> Back to overview
          </button>
          <div className="eyebrow">
            <span className="eyebrow-line" /> SQUAD DIRECTORY &amp; PERFORMANCE
          </div>
          <h1>
            Player <em>directory</em>
          </h1>
          <p>
            All 20 tracked TeamB players from the 2020 GPS/IMU dataset with recording availability,
            distance, speed zones, sprint counts, and valid heart-rate metrics.
          </p>
        </div>

        <button className="button-primary" onClick={() => void fetchPlayers()} disabled={loading}>
          <RefreshCw size={15} className={loading ? 'spin' : ''} />
          {loading ? 'Loading' : 'Refresh players'}
        </button>
      </div>

      <div className="kpi-grid-4">
        <div className="kpi-tile">
          <span className="kpi-tile-label">Players Matched</span>
          <span className="kpi-tile-value lime">{loading ? '—' : players.length}</span>
          <span className="kpi-tile-sub">Out of 20 tracked squad players</span>
        </div>
        <div className="kpi-tile">
          <span className="kpi-tile-label">Mean Active Coverage</span>
          <span className="kpi-tile-value blue">
            {loading || !squadStats.avgCoverage ? '—' : `${squadStats.avgCoverage}%`}
          </span>
          <span className="kpi-tile-sub">Recorded vs active period days</span>
        </div>
        <div className="kpi-tile">
          <span className="kpi-tile-label">Peak Max Speed</span>
          <span className="kpi-tile-value amber">
            {loading || !squadStats.maxSpeed ? '—' : `${squadStats.maxSpeed} m/s`}
          </span>
          <span className="kpi-tile-sub">Across filtered squad records</span>
        </div>
        <div className="kpi-tile">
          <span className="kpi-tile-label">Sustained Sprints (&ge;1s)</span>
          <span className="kpi-tile-value">
            {loading ? '—' : squadStats.totalSprints.toLocaleString()}
          </span>
          <span className="kpi-tile-sub">Provisional &ge;7.0 m/s bout count</span>
        </div>
      </div>

      <section className="surface-card filter-toolbar">
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flex: '1 1 220px' }}>
          <Search size={15} color="#8295ae" />
          <input
            className="input-dark"
            style={{ width: '100%' }}
            value={localSearch}
            onChange={(e) => setLocalSearch(e.target.value)}
            placeholder="Filter by player label or UUID (e.g. 101fbccc)..."
            aria-label="Filter players"
          />
        </div>

        <select
          className="select-dark"
          value={availability}
          onChange={(e) => setAvailability(e.target.value)}
          aria-label="Filter by data availability"
        >
          <option value="all">All availability tiers</option>
          <option value="high">High coverage (&ge;55%)</option>
          <option value="moderate">Moderate coverage (45–54%)</option>
          <option value="lower">Lower coverage (&lt;45%)</option>
        </select>

        <select
          className="select-dark"
          value={sortBy}
          onChange={(e) => setSortBy(e.target.value)}
          aria-label="Sort players by"
        >
          <option value="recording_days">Sort: Recording days</option>
          <option value="active_coverage_percentage">Sort: Active availability %</option>
          <option value="total_distance_m">Sort: Total distance</option>
          <option value="high_speed_distance_m">Sort: High-speed running</option>
          <option value="sprint_count">Sort: Sprint count</option>
          <option value="max_speed_m_s">Sort: Max speed</option>
        </select>
      </section>

      <section className="surface-card player-table-card">
        <div className="player-table-heading">
          <div>
            <span className="section-overline">CLICK ANY PLAYER FOR FULL PROFILE</span>
            <h2>Squad performance &amp; availability ({players.length})</h2>
          </div>
          <div style={{ display: 'flex', gap: 12, fontSize: 10, color: '#8295ae' }}>
            <span><CalendarDays size={13} style={{ verticalAlign: 'middle' }} /> Jun–Dec 2020</span>
            <span><Gauge size={13} style={{ verticalAlign: 'middle' }} /> HSR &ge;5.5 m/s</span>
            <span><Zap size={13} style={{ verticalAlign: 'middle' }} /> Sprint &ge;7.0 m/s</span>
            <span><HeartPulse size={13} style={{ verticalAlign: 'middle' }} /> Valid HR only</span>
          </div>
        </div>

        {error && (
          <div className="api-error">
            <AlertTriangle size={17} />
            <div>
              <strong>Unable to load player records</strong>
              <span>{error}</span>
            </div>
            <button onClick={() => void fetchPlayers()}>Retry</button>
          </div>
        )}

        {loading ? (
          <div className="loading-box">Loading 20 player profiles…</div>
        ) : !error && players.length === 0 ? (
          <div className="player-empty-state">
            <Users size={28} />
            <strong>No matching players</strong>
            <span>Try clearing your search or availability filter.</span>
          </div>
        ) : !error ? (
          <div className="player-table-wrapper">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Player</th>
                  <th>Recording Days</th>
                  <th>Availability</th>
                  <th>Total Distance</th>
                  <th>Avg / Max Speed</th>
                  <th>High-Speed Run</th>
                  <th>Sprint Count / Dist</th>
                  <th>Mean HR (Valid)</th>
                </tr>
              </thead>
              <tbody>
                {players.map((p) => (
                  <tr
                    key={p.player_name}
                    className="clickable"
                    onClick={() => void openPlayerProfile(p.player_name)}
                  >
                    <td>
                      <div className="player-name-cell">
                        <div className="player-avatar">
                          <Activity size={15} />
                        </div>
                        <div>
                          <strong>{p.short_label}</strong>
                          <div style={{ fontSize: 9, color: '#6e829b' }}>
                            {p.first_recording} → {p.last_recording}
                          </div>
                        </div>
                      </div>
                    </td>
                    <td>
                      <strong>{p.recording_days}</strong> / {p.active_period_days ?? '—'}d
                      <div style={{ fontSize: 9, color: '#6e829b' }}>
                        {p.missing_days ?? 0} missing days
                      </div>
                    </td>
                    <td>
                      <span
                        className={`status-pill ${
                          (p.active_coverage_percentage ?? 0) >= 55
                            ? 'ready'
                            : (p.active_coverage_percentage ?? 0) >= 45
                              ? 'blue'
                              : 'amber'
                        }`}
                      >
                        {p.active_coverage_percentage ?? '—'}%
                      </span>
                    </td>
                    <td>
                      <strong>
                        {p.total_distance_m != null
                          ? `${(p.total_distance_m / 1000).toFixed(1)} km`
                          : '—'}
                      </strong>
                      <div style={{ fontSize: 9, color: '#6e829b' }}>
                        {p.mean_daily_distance_m?.toLocaleString() ?? '—'} m/day
                      </div>
                    </td>
                    <td>
                      {p.mean_speed_m_s ?? '—'} / <strong>{p.max_speed_m_s ?? '—'}</strong> m/s
                    </td>
                    <td>
                      {p.high_speed_distance_m != null
                        ? `${(p.high_speed_distance_m / 1000).toFixed(2)} km`
                        : '—'}
                    </td>
                    <td>
                      <strong>{p.sprint_count ?? '—'}</strong> bouts
                      <div style={{ fontSize: 9, color: '#6e829b' }}>
                        {p.sprint_distance_m?.toLocaleString() ?? '—'} m ({p.sprint_days} days)
                      </div>
                    </td>
                    <td>
                      {p.mean_heart_rate != null ? `${p.mean_heart_rate} bpm` : '—'}
                      <div style={{ fontSize: 9, color: '#6e829b' }}>
                        {p.hr_valid_days} valid days ({p.hr_valid_percentage ?? 0}%)
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : null}
      </section>
    </div>
  );
}
