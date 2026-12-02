import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Bell,
  BrainCircuit,
  CalendarDays,
  ChevronDown,
  ChevronRight,
  CircleHelp,
  ClipboardList,
  Cpu,
  Database,
  Dumbbell,
  FileText,
  FileVideo,
  Gauge,
  HeartPulse,
  LayoutDashboard,
  Menu,
  RefreshCw,
  Search,
  Settings2,
  ShieldAlert,
  ShieldCheck,
  Users,
  X,
  Zap,
} from 'lucide-react';
import { API_BASE, apiFetch, type CapstoneSummary } from './api/client';
import { DataOperations } from './components/DataOperations';
import { ExplainableAI } from './components/ExplainableAI';
import { MetricCard } from './components/MetricCard';
import { ModelPerformance } from './components/ModelPerformance';
import { PlayerDirectory } from './components/PlayerDirectory';
import { ReportsView } from './components/ReportsView';
import { RiskDistribution } from './components/RiskDistribution';
import { RiskIntelligence } from './components/RiskIntelligence';
import { SettingsView } from './components/SettingsView';
import { VideoStudio } from './components/VideoStudio';
import { WorkloadAnalytics } from './components/WorkloadAnalytics';
import { WorkloadPreview } from './components/WorkloadPreview';
import './App.css';

export interface DashboardData {
  total_players: number;
  daily_player_records: number;
  raw_rows_read: number;
  gps_dropout_fraction: number;
  high_risk_players: number | null;
  moderate_risk_players: number | null;
  low_risk_players: number | null;
  model_accuracy: number | null;
  active_model: string;
  risk_categories_available: boolean;
  date_min?: string;
  date_max?: string;
}

type SectionKey =
  | 'dashboard'
  | 'players'
  | 'injury'
  | 'workload'
  | 'video'
  | 'models'
  | 'explainability'
  | 'dataset'
  | 'reports'
  | 'settings';

const navigation = [
  { key: 'dashboard' as const, label: 'Overview', icon: LayoutDashboard, group: 'WORKSPACE' },
  { key: 'players' as const, label: 'Players & GPS', icon: Users, group: 'WORKSPACE' },
  { key: 'injury' as const, label: 'Injury risk', icon: ShieldAlert, group: 'WORKSPACE' },
  { key: 'workload' as const, label: 'Workload analytics', icon: Dumbbell, group: 'ANALYTICS' },
  { key: 'video' as const, label: 'Video analysis', icon: FileVideo, group: 'ANALYTICS' },
  { key: 'models' as const, label: 'Model performance', icon: Cpu, group: 'INTELLIGENCE' },
  { key: 'explainability' as const, label: 'AI explainability', icon: BrainCircuit, group: 'INTELLIGENCE' },
  { key: 'dataset' as const, label: 'Dataset', icon: Database, group: 'INTELLIGENCE' },
  { key: 'reports' as const, label: 'Reports', icon: FileText, group: 'SYSTEM' },
  { key: 'settings' as const, label: 'Settings', icon: Settings2, group: 'SYSTEM' },
];

function App() {
  const [dashboardData, setDashboardData] = useState<DashboardData | null>(null);
  const [apiStatus, setApiStatus] = useState<'Connecting' | 'Connected' | 'Disconnected'>('Connecting');
  const [loading, setLoading] = useState(true);
  const [errorMessage, setErrorMessage] = useState('');
  const [activeSection, setActiveSection] = useState<SectionKey>('dashboard');
  const [searchQuery, setSearchQuery] = useState('');
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [lastUpdated, setLastUpdated] = useState<Date | null>(null);

  const fetchDashboard = useCallback(async () => {
    setLoading(true);
    setErrorMessage('');
    try {
      const summary = await apiFetch<CapstoneSummary>('/api/capstone/summary');
      const data: DashboardData = {
        total_players: Number(summary.total_players ?? summary.players ?? 0),
        daily_player_records: Number(summary.daily_player_records ?? summary.records ?? 0),
        raw_rows_read: Number(summary.raw_rows_read ?? 0),
        gps_dropout_fraction: Number(summary.gps_dropout_fraction ?? 0),
        high_risk_players: null,
        moderate_risk_players: null,
        low_risk_players: null,
        model_accuracy: summary.model_accuracy ?? null,
        active_model: summary.active_model || 'NOT TRAINED — validated injury labels required',
        risk_categories_available: Boolean(summary.risk_categories_available),
        date_min: summary.date_min ?? undefined,
        date_max: summary.date_max ?? undefined,
      };
      setDashboardData(data);
      setApiStatus('Connected');
      setLastUpdated(new Date());
    } catch (error) {
      setApiStatus('Disconnected');
      setErrorMessage(
        error instanceof Error ? error.message : 'Unable to load capstone dashboard data',
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void fetchDashboard();
  }, [fetchDashboard]);

  const metrics = useMemo(
    () => [
      {
        label: 'Players tracked',
        value: dashboardData?.total_players ?? '—',
        detail: 'Real GPS/IMU squad',
        icon: Users,
        tone: 'blue' as const,
        trend: '2020 dataset',
      },
      {
        label: 'Daily records',
        value: dashboardData?.daily_player_records?.toLocaleString() ?? '—',
        detail: `${dashboardData?.date_min ?? '2020-06-01'} → ${dashboardData?.date_max ?? '2020-12-13'}`,
        icon: CalendarDays,
        tone: 'green' as const,
        trend: '1,837 parquet files',
      },
      {
        label: 'Raw observations',
        value: dashboardData?.raw_rows_read
          ? `${(dashboardData.raw_rows_read / 1_000_000).toFixed(1)}M`
          : '—',
        detail: 'GPS and 10Hz/100Hz IMU',
        icon: Database,
        tone: 'amber' as const,
        trend: 'Source dataset',
      },
      {
        label: 'GPS dropouts',
        value: dashboardData
          ? `${(dashboardData.gps_dropout_fraction * 100).toFixed(2)}%`
          : '—',
        detail: 'Timestamp-level QC',
        icon: AlertTriangle,
        tone: 'red' as const,
        trend: 'Quality metric',
      },
    ],
    [dashboardData],
  );

  const groups = ['WORKSPACE', 'ANALYTICS', 'INTELLIGENCE', 'SYSTEM'];

  return (
    <div className="app-shell">
      <aside className={`sidebar ${sidebarOpen ? 'sidebar-open' : ''}`}>
        <div className="brand-lockup">
          <div className="brand-mark">
            <Activity size={22} strokeWidth={2.6} />
          </div>
          <div className="brand-copy">
            <strong>
              FOOTBALL<span>AI</span>
            </strong>
            <small>INJURY INTELLIGENCE</small>
          </div>
          <button
            className="mobile-close"
            onClick={() => setSidebarOpen(false)}
            aria-label="Close navigation"
          >
            <X size={18} />
          </button>
        </div>

        <div className="workspace-switcher">
          <div className="workspace-avatar">MIT</div>
          <div>
            <strong>Capstone workspace</strong>
            <span>MIT-WPU · 2026–27</span>
          </div>
          <ChevronDown size={15} />
        </div>

        <nav className="main-nav" aria-label="Main navigation">
          {groups.map((group) => (
            <div className="nav-group" key={group}>
              <div className="nav-group-label">{group}</div>
              {navigation
                .filter((item) => item.group === group)
                .map((item) => {
                  const Icon = item.icon;
                  return (
                    <button
                      key={item.key}
                      className={`nav-link ${activeSection === item.key ? 'active' : ''}`}
                      onClick={() => {
                        setActiveSection(item.key);
                        setSidebarOpen(false);
                      }}
                    >
                      <Icon size={17} strokeWidth={1.9} />
                      <span>{item.label}</span>
                      {item.key === 'injury' && <i className="nav-live-dot" />}
                    </button>
                  );
                })}
            </div>
          ))}
        </nav>

        <div className="sidebar-spacer" />

        <div className="sidebar-help">
          <div className="help-icon">
            <CircleHelp size={17} />
          </div>
          <div>
            <strong>Research prototype</strong>
            <span>Not for clinical decisions</span>
          </div>
          <ChevronRight size={15} />
        </div>

        <div className="sidebar-user">
          <div className="user-avatar">AK</div>
          <div className="user-meta">
            <strong>Atharva K.</strong>
            <span>Capstone researcher</span>
          </div>
          <button aria-label="User settings" onClick={() => setActiveSection('settings')}>
            <ChevronDown size={16} />
          </button>
        </div>
      </aside>

      {sidebarOpen && (
        <button
          className="sidebar-backdrop"
          aria-label="Close navigation overlay"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      <main className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button
              className="mobile-menu"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open navigation"
            >
              <Menu size={20} />
            </button>
            <div className="breadcrumb">
              WORKSPACE <ChevronRight size={13} /> <span>{activeSection.toUpperCase()}</span>
            </div>
          </div>

          <div className="topbar-right">
            <label className="global-search">
              <Search size={16} />
              <input
                value={searchQuery}
                onChange={(event) => setSearchQuery(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === 'Enter' && activeSection === 'dashboard' && searchQuery.trim()) {
                    setActiveSection('players');
                  }
                }}
                placeholder="Search players / dataset"
                aria-label="Search workspace"
              />
              <kbd>Enter</kbd>
            </label>
            <button
              className="top-icon"
              aria-label="System status"
              onClick={() => setActiveSection('settings')}
            >
              <Bell size={18} />
              <i />
            </button>
            <div className="top-avatar">AK</div>
          </div>
        </header>

        {activeSection === 'dashboard' ? (
          <div className="page-content">
            <section className="page-heading">
              <div>
                <div className="eyebrow">
                  <span className="eyebrow-line" /> PERFORMANCE INTELLIGENCE
                </div>
                <h1>
                  Dashboard <em>overview</em>
                </h1>
                <p>Live GPS/IMU dataset metrics, workload telemetry, and model readiness status.</p>
              </div>
              <div className="heading-actions">
                <div className="date-chip">
                  <CalendarDays size={15} />{' '}
                  <span>{new Intl.DateTimeFormat('en', { dateStyle: 'medium' }).format(new Date())}</span>
                </div>
                <button
                  className="button-primary"
                  onClick={() => void fetchDashboard()}
                  disabled={loading}
                >
                  <RefreshCw size={15} className={loading ? 'spin' : ''} />
                  {loading ? 'Refreshing' : 'Refresh data'}
                </button>
              </div>
            </section>

            <section className="hero-banner">
              <div className="hero-grid-pattern" />
              <div className="hero-copy">
                <div className="hero-kicker">
                  <Zap size={13} /> AI-POWERED SPORTS RESEARCH
                </div>
                <h2>
                  Understand load.
                  <br />
                  <span>Respect model integrity.</span>
                </h2>
                <p>
                  1,837 daily GPS/IMU sessions across 20 players connected live. Injury classification
                  remains strictly marked NOT TRAINED until aligned injury labels are available.
                </p>
                <div className="hero-meta">
                  <span>
                    <i className={`status-pulse ${apiStatus === 'Connected' ? 'is-online' : ''}`} /> API{' '}
                    {apiStatus}
                  </span>
                  <span className="hero-divider" />
                  <span>MIT-WPU · 2026–27</span>
                </div>
              </div>
              <div className="hero-visual" aria-hidden="true">
                <div className="orbit orbit-one" />
                <div className="orbit orbit-two" />
                <div className="orbit orbit-three" />
                <div className="orbit-core">
                  <Activity size={39} />
                </div>
                <div className="orbit-node node-one">
                  <HeartPulse size={17} />
                </div>
                <div className="orbit-node node-two">
                  <Gauge size={17} />
                </div>
                <div className="orbit-node node-three">
                  <BrainCircuit size={17} />
                </div>
                <div className="visual-caption">
                  PLAYER
                  <br />
                  INTELLIGENCE
                </div>
              </div>
              <div className="hero-corner-label">CAPSTONE / LIVE</div>
            </section>

            <section className="section-toolbar">
              <div>
                <span className="section-overline">SQUAD SNAPSHOT</span>
                <h2>Key indicators</h2>
              </div>
              <div className="live-badge">
                <span /> LIVE API DATA
              </div>
            </section>
            <section className="metrics-grid">
              {metrics.map((metric, index) => (
                <MetricCard key={metric.label} {...metric} loading={loading} index={index} />
              ))}
            </section>

            {errorMessage && (
              <div className="api-error">
                <AlertTriangle size={17} />
                <div>
                  <strong>Could not load dashboard data</strong>
                  <span>
                    {errorMessage}. Check that FastAPI is running at {API_BASE}.
                  </span>
                </div>
                <button onClick={() => void fetchDashboard()}>Retry</button>
              </div>
            )}

            <section className="analytics-grid">
              <div className="surface-card risk-card">
                <div className="card-heading">
                  <div>
                    <span className="section-overline">SQUAD HEALTH</span>
                    <h3>Injury risk distribution</h3>
                    <p>Injury predictions require validated injury labels and a trained model.</p>
                  </div>
                  <button
                    className="subtle-icon"
                    aria-label="Inspect risk intelligence"
                    onClick={() => setActiveSection('injury')}
                  >
                    <CircleHelp size={17} />
                  </button>
                </div>
                <RiskDistribution data={dashboardData} loading={loading} />
                <div className="card-footnote">
                  <span>
                    <i className="footnote-dot" /> NOT TRAINED
                  </span>
                  <span>0 overlapping injury-GPS dates</span>
                </div>
              </div>

              <div className="surface-card model-card">
                <div className="card-heading">
                  <div>
                    <span className="section-overline">MODEL INTELLIGENCE</span>
                    <h3>Model status</h3>
                    <p>Injury classifier status vs. fitted workload forecasting models.</p>
                  </div>
                  <div className="model-icon">
                    <BrainCircuit size={19} />
                  </div>
                </div>
                <div className="model-nameplate">
                  <div className="model-symbol">
                    <BrainCircuit size={21} />
                  </div>
                  <div>
                    <span>INJURY CLASSIFIER</span>
                    <strong>
                      {dashboardData?.active_model ?? (loading ? 'Loading…' : 'NOT TRAINED')}
                    </strong>
                  </div>
                  <span className="model-state not-ready">NOT TRAINED</span>
                </div>
                <div className="accuracy-block">
                  <div>
                    <span>Reported injury accuracy</span>
                    <strong>
                      {dashboardData?.model_accuracy == null
                        ? 'NOT TRAINED'
                        : `${dashboardData.model_accuracy}%`}
                    </strong>
                  </div>
                  <div className="accuracy-track">
                    <span
                      style={{
                        width: `${Math.max(0, Math.min(100, dashboardData?.model_accuracy ?? 0))}%`,
                      }}
                    />
                  </div>
                </div>
                <div className="model-details">
                  <div>
                    <span>Workload SHAP</span>
                    <strong>Ridge / XGB / TF / LSTM</strong>
                  </div>
                  <div>
                    <span>Pose estimation</span>
                    <strong>PENDING</strong>
                  </div>
                  <div>
                    <span>Last response</span>
                    <strong>
                      {lastUpdated
                        ? lastUpdated.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
                        : '—'}
                    </strong>
                  </div>
                </div>
                <div className="integrity-note">
                  <ShieldCheck size={15} />
                  <span>
                    GPS/IMU data connected. Injury labels overlapping the Jun–Dec 2020 GPS window are
                    not available yet, so injury risk predictions remain locked.
                  </span>
                </div>
              </div>
            </section>

            <section className="lower-grid">
              <div className="surface-card workload-card">
                <div className="card-heading">
                  <div>
                    <span className="section-overline">TRAINING LOAD (GPS PROXY)</span>
                    <h3>Workload analytics</h3>
                    <p>Weekly external GPS distance summed across all 20 players.</p>
                  </div>
                  <span className="live-badge">
                    <span /> LIVE SERIES
                  </span>
                </div>
                <WorkloadPreview onOpenWorkload={() => setActiveSection('workload')} />
              </div>

              <div className="surface-card pipeline-card">
                <div className="card-heading">
                  <div>
                    <span className="section-overline">PROJECT PROGRESS</span>
                    <h3>Capstone pipeline</h3>
                    <p>Live module readiness status.</p>
                  </div>
                  <ClipboardList size={19} className="heading-muted-icon" />
                </div>
                <div className="pipeline-list">
                  <div className="pipeline-step complete">
                    <div className="step-marker">
                      <span>01</span>
                    </div>
                    <div>
                      <strong>GPS/IMU dataset &amp; quality</strong>
                      <small>1,837 files · 20 players · sprint bouts extracted</small>
                    </div>
                    <span className="step-status">READY</span>
                  </div>
                  <div className="pipeline-step complete">
                    <div className="step-marker">
                      <span>02</span>
                    </div>
                    <div>
                      <strong>Workload &amp; performance APIs</strong>
                      <small>Daily/weekly proxies &amp; parquet streaming</small>
                    </div>
                    <span className="step-status">READY</span>
                  </div>
                  <div className="pipeline-step complete">
                    <div className="step-marker">
                      <span>03</span>
                    </div>
                    <div>
                      <strong>Workload SHAP explainability</strong>
                      <small>Live LinearExplainer &amp; Tree/Sequence SHAP</small>
                    </div>
                    <span className="step-status">READY</span>
                  </div>
                  <div className="pipeline-step current">
                    <div className="step-marker">
                      <span>04</span>
                    </div>
                    <div>
                      <strong>Computer vision upload studio</strong>
                      <small>Upload &amp; storage live · pose estimation pending</small>
                    </div>
                    <span className="step-status">READY · 4 COMPLETED</span>
                  </div>
                  <div className="pipeline-step">
                    <div className="step-marker">
                      <span>05</span>
                    </div>
                    <div>
                      <strong>Validated injury classifier</strong>
                      <small>Blocked awaiting aligned injury labels</small>
                    </div>
                    <span className="step-status pending">NOT TRAINED</span>
                  </div>
                </div>
              </div>
            </section>

            <footer className="app-footer">
              <span>
                FOOTBALL AI <b>·</b> INJURY INTELLIGENCE
              </span>
              <span>MIT-WPU Capstone 2026–27 · Research prototype · Not for clinical decisions</span>
              <span>
                {lastUpdated
                  ? `Updated ${lastUpdated.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`
                  : 'Waiting for first API response'}
              </span>
            </footer>
          </div>
        ) : activeSection === 'players' ? (
          <PlayerDirectory searchQuery={searchQuery} onBack={() => setActiveSection('dashboard')} />
        ) : activeSection === 'workload' ? (
          <WorkloadAnalytics onBack={() => setActiveSection('dashboard')} />
        ) : activeSection === 'injury' ? (
          <RiskIntelligence searchQuery={searchQuery} onBack={() => setActiveSection('dashboard')} />
        ) : activeSection === 'video' ? (
          <VideoStudio />
        ) : activeSection === 'models' ? (
          <ModelPerformance onBack={() => setActiveSection('dashboard')} />
        ) : activeSection === 'explainability' ? (
          <ExplainableAI onBack={() => setActiveSection('dashboard')} />
        ) : activeSection === 'dataset' ? (
          <DataOperations searchQuery={searchQuery} onBack={() => setActiveSection('dashboard')} />
        ) : activeSection === 'reports' ? (
          <ReportsView onBack={() => setActiveSection('dashboard')} />
        ) : (
          <SettingsView onBack={() => setActiveSection('dashboard')} />
        )}
      </main>
    </div>
  );
}

export default App;
