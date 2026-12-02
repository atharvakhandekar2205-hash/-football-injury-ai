export const API_BASE = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';

export async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, init);
  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const errBody = await response.json();
      if (errBody?.detail) {
        detail = typeof errBody.detail === 'string' ? errBody.detail : JSON.stringify(errBody.detail);
      }
    } catch {
      // keep default HTTP status message
    }
    throw new Error(detail);
  }
  return (await response.json()) as T;
}

export interface CapstoneSummary {
  status: string;
  records: number;
  daily_player_records: number;
  players: number;
  total_players: number;
  parquet_files_found: number;
  raw_rows_read: number | null;
  timestamp_level_rows: number | null;
  gps_dropout_fraction: number | null;
  gps_dropout_rows: number | null;
  date_min: string | null;
  date_max: string | null;
  sprint_counts_available: boolean;
  active_model: string;
  model_status: string;
  model_trained: boolean;
  model_accuracy: number | null;
  risk_categories_available: boolean;
  workload_forecasting_models_available: boolean;
}

export interface PlayerRecord {
  player_index: number;
  player_name: string;
  player_uuid: string;
  short_label: string;
  team: string;
  recording_days: number;
  total_sessions: number;
  first_recording: string;
  last_recording: string;
  active_period_days: number | null;
  missing_days: number | null;
  active_coverage_percentage: number | null;
  global_coverage_percentage: number | null;
  availability_tier: string;
  total_observations: number;
  gps_missing_percentage: number | null;
  hr_valid_percentage: number | null;
  hr_valid_days: number;
  mean_heart_rate: number | null;
  total_distance_m: number | null;
  mean_daily_distance_m: number | null;
  high_speed_distance_m: number | null;
  sprint_distance_m: number | null;
  sprint_days: number;
  sprint_count: number | null;
  sprint_entries: number | null;
  mean_speed_m_s: number | null;
  max_speed_m_s: number | null;
  mean_session_duration_min: number | null;
  total_duration_min: number | null;
  total_player_load_proxy: number | null;
  mean_daily_player_load_proxy: number | null;
  mean_imu_magnitude: number | null;
  mean_gyro_magnitude: number | null;
  latest_session_date: string;
  latest_acute_7d_distance_m: number | null;
  latest_chronic_28d_distance_m: number | null;
  latest_acwr: number | null;
}

export interface PlayerSessionRow {
  player_name: string;
  date: string;
  session_duration_min: number | null;
  total_distance_m: number | null;
  high_speed_distance_m: number | null;
  sprint_distance_m: number | null;
  sprint_count: number | null;
  sprint_entries: number | null;
  hsr_bout_count: number | null;
  observations: number;
  gps_dropouts: number;
  suspicious_acceleration: number;
  mean_speed_m_s: number | null;
  max_speed_m_s: number | null;
  mean_heart_rate: number | null;
  heart_rate_valid_fraction: number | null;
  mean_imu_magnitude: number | null;
  mean_gyro_magnitude: number | null;
  acute_7d_distance_m: number | null;
  chronic_28d_distance_m: number | null;
  acute_chronic_ratio: number | null;
  gps_dropout_fraction: number | null;
}

export interface PlayerWeeklySummary {
  week: string;
  week_start: string;
  sessions: number;
  total_distance_m: number | null;
  high_speed_distance_m: number | null;
  sprint_distance_m: number | null;
  sprint_count: number | null;
  max_speed_m_s: number | null;
  mean_speed_m_s: number | null;
  duration_min: number | null;
  mean_heart_rate: number | null;
}

export interface TelemetryResponse {
  player_name: string;
  date: string;
  parquet_file: string;
  raw_rows: number;
  bin_seconds: number;
  points: number;
  gps_points?: number;
  telemetry: Array<{
    time: string;
    mean_speed_m_s: number;
    max_speed_m_s: number;
    mean_heart_rate: number | null;
    mean_inst_acc_impulse: number;
    lat?: number | null;
    lon?: number | null;
    samples: number;
  }>;
  gps_track?: Array<{
    time: string;
    lat: number;
    lon: number;
    speed: number;
  }>;
}

export interface WorkloadAnalyticsResponse {
  daily_summary: Array<{
    date: string;
    active_players: number;
    mean_distance_m: number | null;
    total_distance_m: number | null;
    mean_hsr_m: number | null;
    mean_sprint_distance_m: number | null;
    total_sprint_count: number | null;
    mean_sprint_count: number | null;
    mean_acwr_proxy: number | null;
    mean_duration_min: number | null;
  }>;
  weekly_summary: Array<{
    week: string;
    week_start: string;
    sessions: number;
    active_players: number;
    total_distance_km: number | null;
    mean_session_distance_m: number | null;
    total_hsr_km: number | null;
    total_sprint_m: number | null;
    total_sprint_count: number | null;
    mean_acwr_proxy: number | null;
    mean_duration_min: number | null;
  }>;
  player_comparison: Array<{
    player_name: string;
    short_label: string;
    sessions: number;
    total_distance_km: number | null;
    mean_daily_distance_m: number | null;
    total_hsr_m: number | null;
    total_sprint_m: number | null;
    total_sprint_count: number | null;
    mean_speed_m_s: number | null;
    max_speed_m_s: number | null;
    mean_duration_min: number | null;
    mean_heart_rate: number | null;
    latest_acwr_proxy: number | null;
  }>;
  methodology_note: string;
  proxy_vs_validated: {
    gps_derived_proxies: string[];
    validated_clinical_measurements_missing: string[];
  };
}
