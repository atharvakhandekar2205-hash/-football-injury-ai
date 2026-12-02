import { useCallback, useEffect, useState, type FormEvent } from 'react';
import {
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  Clock,
  FileVideo,
  RefreshCw,
  Trash2,
  Upload,
  Activity,
  ShieldAlert,
} from 'lucide-react';
import { API_BASE, apiFetch, type PlayerRecord } from '../api/client';
import './Modules.css';

interface VideoStatusResponse {
  upload_infrastructure: string;
  validation_enabled: boolean;
  allowed_extensions: string[];
  max_file_size_mb: number;
  pose_estimation_status: string;
  pose_estimation_functional: boolean;
  uploaded_videos_count: number;
  pending_pose_count: number;
  offline_benchmark_samples: number;
  message: string;
}

interface UploadedVideo {
  id: number;
  filename: string;
  stored_filename: string;
  content_type: string | null;
  file_size_bytes: number;
  sha256: string;
  player_name: string | null;
  notes: string | null;
  validation_status: string;
  pose_estimation_status: string;
  uploaded_at: string;
}

interface BenchmarkVideo {
  filename: string;
  width: number;
  height: number;
  fps: number;
  duration_seconds: number;
  orientation: string;
  detected_frames: number | null;
  usable_frames: number | null;
  usable_percent: number | null;
  quality_category: string | null;
}

interface VideoListResponse {
  uploaded_videos: UploadedVideo[];
  uploaded_count: number;
  pose_estimation_status: string;
  offline_benchmarks: BenchmarkVideo[];
  offline_benchmark_note: string;
}


interface BiomechanicsResponse {
  status: string;
  module: string;
  total_videos: number;
  player_mapping: string;
  injury_predictions_available: boolean;
  message: string;
  videos: Array<Record<string, string | number | boolean | null>>;
}

interface Props {
  onBack: () => void;
}

export function VideoAnalysis({ onBack }: Props) {
  const [status, setStatus] = useState<VideoStatusResponse | null>(null);
  const [listData, setListData] = useState<VideoListResponse | null>(null);
  const [biomechanics, setBiomechanics] = useState<BiomechanicsResponse | null>(null);
  const [biomechanicsError, setBiomechanicsError] = useState('');

  const [players, setPlayers] = useState<PlayerRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [playerName, setPlayerName] = useState('');
  const [notes, setNotes] = useState('');
  const [uploading, setUploading] = useState(false);
  const [uploadMessage, setUploadMessage] = useState('');
  const [uploadError, setUploadError] = useState('');

  const loadAll = useCallback(async () => {
    void apiFetch<BiomechanicsResponse>('/api/biomechanics/videos')
      .then(data => {
        setBiomechanics(data);
        setBiomechanicsError('');
      })
      .catch(err => {
        setBiomechanics(null);
        setBiomechanicsError(err instanceof Error ? err.message : 'Unable to load biomechanics');
      });

    setLoading(true);
    setError('');
    try {
      const [st, ls, pl] = await Promise.all([
        apiFetch<VideoStatusResponse>('/api/video/status'),
        apiFetch<VideoListResponse>('/api/video/list'),
        apiFetch<{ players: PlayerRecord[] }>('/api/capstone/players'),
      ]);
      setStatus(st);
      setListData(ls);
      setPlayers(pl.players);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load video pipeline status');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  const handleUpload = async (e: FormEvent) => {
    e.preventDefault();
    setUploadError('');
    setUploadMessage('');

    if (!selectedFile) {
      setUploadError('Please select a video file (.mp4, .mov, .avi, or .webm).');
      return;
    }

    const ext = selectedFile.name.slice(selectedFile.name.lastIndexOf('.')).toLowerCase();
    if (!['.mp4', '.mov', '.avi', '.webm'].includes(ext)) {
      setUploadError(`Unsupported format "${ext}". Allowed: .mp4, .mov, .avi, .webm`);
      return;
    }

    if (selectedFile.size > 200 * 1024 * 1024) {
      setUploadError('File exceeds maximum allowed size of 200 MB.');
      return;
    }

    setUploading(true);
    try {
      const form = new FormData();
      form.append('file', selectedFile);
      if (playerName) form.append('player_name', playerName);
      if (notes.trim()) form.append('notes', notes.trim());

      const resp = await fetch(`${API_BASE}/api/video/upload`, {
        method: 'POST',
        body: form,
      });

      const body = await resp.json();
      if (!resp.ok) {
        throw new Error(body?.detail || `Upload failed (HTTP ${resp.status})`);
      }

      setUploadMessage(body.message || 'Video uploaded successfully.');
      setSelectedFile(null);
      setNotes('');
      await loadAll();
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : 'Video upload failed');
    } finally {
      setUploading(false);
    }
  };

  const handleDelete = async (id: number) => {
    try {
      await apiFetch(`/api/video/${id}`, { method: 'DELETE' });
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete video');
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
            <span className="eyebrow-line" /> COMPUTER VISION
          </div>
          <h1>
            Video analysis <em>studio</em>
          </h1>
          <p>
            Video upload, validation, SHA-256 integrity storage, and processing status tracking.
            Live pose estimation remains explicitly marked PENDING until functional.
          </p>
        </div>

        <button className="button-primary" onClick={() => void loadAll()} disabled={loading}>
          <RefreshCw size={15} className={loading ? 'spin' : ''} />
          Refresh status
        </button>
      </div>

      {status && (
        <>
          <div className="callout-banner">
            <Clock size={18} />
            <div>
              <strong>POSE ESTIMATION STATUS: {status.pose_estimation_status}</strong>
              {status.message}
            </div>
          </div>

          <div className="kpi-grid-4">
            <div className="kpi-tile">
              <span className="kpi-tile-label">Upload &amp; Storage</span>
              <span className="kpi-tile-value lime">{status.upload_infrastructure.toUpperCase()}</span>
              <span className="kpi-tile-sub">
                Max {status.max_file_size_mb} MB · {status.allowed_extensions.join(', ')}
              </span>
            </div>
            <div className="kpi-tile">
              <span className="kpi-tile-label">Live Pose Estimation</span>
              <span className="kpi-tile-value amber">{status.pose_estimation_status}</span>
              <span className="kpi-tile-sub">Worker integration pending</span>
            </div>
            <div className="kpi-tile">
              <span className="kpi-tile-label">Uploaded Videos</span>
              <span className="kpi-tile-value blue">{status.uploaded_videos_count}</span>
              <span className="kpi-tile-sub">{status.pending_pose_count} awaiting pose pipeline</span>
            </div>
            <div className="kpi-tile">
              <span className="kpi-tile-label">Offline Research Clips</span>
              <span className="kpi-tile-value">{status.offline_benchmark_samples}</span>
              <span className="kpi-tile-sub">Pre-audited in video-processing/</span>
            </div>
          </div>
        </>
      )}

      {error && (
        <div className="api-error">
          <AlertTriangle size={17} />
          <div>
            <strong>Video API error</strong>
            <span>{error}</span>
          </div>
          <button onClick={() => void loadAll()}>Retry</button>
        </div>
      )}

      <section className="surface-card chart-card">
        <span className="section-overline">UPLOAD &amp; VALIDATION</span>
        <h3 style={{ margin: '6px 0 12px' }}>Upload training or match clip</h3>

        <form className="upload-dropzone" onSubmit={(e) => void handleUpload(e)}>
          <div className="upload-form-row">
            <input
              type="file"
              accept=".mp4,.mov,.avi,.webm"
              className="input-dark"
              onChange={(e) => setSelectedFile(e.target.files?.[0] ?? null)}
              aria-label="Select video file"
            />
            <select
              className="select-dark"
              value={playerName}
              onChange={(e) => setPlayerName(e.target.value)}
              aria-label="Associate player"
            >
              <option value="">Optional: Associate player</option>
              {players.map((p) => (
                <option key={p.player_name} value={p.player_name}>
                  {p.short_label}
                </option>
              ))}
            </select>
            <input
              type="text"
              className="input-dark"
              placeholder="Optional clip notes..."
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
              aria-label="Video notes"
            />
            <button type="submit" className="button-primary" disabled={uploading}>
              <Upload size={14} />
              {uploading ? 'Uploading…' : 'Upload video'}
            </button>
          </div>

          {uploadError && (
            <div style={{ color: '#ff8ea1', fontSize: 10 }}>
              <AlertTriangle size={13} style={{ verticalAlign: 'middle', marginRight: 5 }} />
              {uploadError}
            </div>
          )}
          {uploadMessage && (
            <div style={{ color: '#b9f36b', fontSize: 10 }}>
              <CheckCircle2 size={13} style={{ verticalAlign: 'middle', marginRight: 5 }} />
              {uploadMessage}
            </div>
          )}
        </form>
      </section>

      <section className="surface-card chart-card">
        <span className="section-overline">UPLOADED VIDEO QUEUE</span>
        <h3 style={{ margin: '6px 0 4px' }}>
          Stored videos ({listData?.uploaded_count ?? 0})
        </h3>

        {!listData || listData.uploaded_videos.length === 0 ? (
          <div className="empty-state-box">
            <FileVideo size={26} />
            <strong>No user videos uploaded yet</strong>
            <span>Upload an .mp4, .mov, .avi, or .webm clip above to test validation and storage.</span>
          </div>
        ) : (
          <div className="data-table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Filename</th>
                  <th>Size</th>
                  <th>SHA-256</th>
                  <th>Validation</th>
                  <th>Pose Estimation</th>
                  <th>Player / Notes</th>
                  <th>Uploaded</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {listData.uploaded_videos.map((v) => (
                  <tr key={v.id}>
                    <td>
                      <strong>{v.filename}</strong>
                    </td>
                    <td>{(v.file_size_bytes / (1024 * 1024)).toFixed(2)} MB</td>
                    <td>
                      <code>{v.sha256.slice(0, 12)}…</code>
                    </td>
                    <td>
                      <span className="status-pill ready">{v.validation_status}</span>
                    </td>
                    <td>
                      <span className="status-pill pending">{v.pose_estimation_status}</span>
                    </td>
                    <td>{v.player_name || v.notes || '—'}</td>
                    <td>{v.uploaded_at}</td>
                    <td>
                      <button
                        className="button-danger"
                        onClick={() => void handleDelete(v.id)}
                        title="Delete uploaded video"
                      >
                        <Trash2 size={12} /> Delete
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {listData && listData.offline_benchmarks.length > 0 && (
        <section className="surface-card chart-card">
          <span className="section-overline">OFFLINE RESEARCH BENCHMARK SAMPLES</span>
          <h3 style={{ margin: '6px 0 4px' }}>
            Pre-recorded MediaPipe benchmark audit ({listData.offline_benchmarks.length} clips)
          </h3>
          <p style={{ margin: 0, fontSize: 10, color: '#8295ae' }}>
            {listData.offline_benchmark_note}
          </p>
          <div className="data-table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Clip</th>
                  <th>Resolution</th>
                  <th>FPS</th>
                  <th>Duration</th>
                  <th>Detected Frames</th>
                  <th>Usable %</th>
                  <th>Quality Tier</th>
                </tr>
              </thead>
              <tbody>
                {listData.offline_benchmarks.map((b) => (
                  <tr key={b.filename}>
                    <td>{b.filename}</td>
                    <td>
                      {b.width}×{b.height} ({b.orientation})
                    </td>
                    <td>{b.fps}</td>
                    <td>{b.duration_seconds}s</td>
                    <td>{b.detected_frames ?? '—'}</td>
                    <td>{b.usable_percent != null ? `${b.usable_percent}%` : '—'}</td>
                    <td>
                      <span
                        className={`status-pill ${
                          b.quality_category === 'HIGH'
                            ? 'ready'
                            : b.quality_category === 'MODERATE'
                              ? 'blue'
                              : 'amber'
                        }`}
                      >
                        {b.quality_category ?? '—'}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* FOOTBALLAI_BIOMECHANICS_UI */}
      <section className="surface-card chart-card biomechanics-panel">
        <div className="biomechanics-heading">
          <div>
            <span className="section-overline">MULTIMODAL RESEARCH · COMPUTER VISION</span>
            <h3 style={{ margin: '6px 0 4px' }}>Biomechanics feature intelligence</h3>
            <p className="biomechanics-description">
              Offline pose-derived measurements aggregated from research video clips.
              Exploratory measurements only; not validated injury thresholds.
            </p>
          </div>
          <Activity size={25} />
        </div>

        {biomechanicsError && (
          <div className="biomechanics-warning">
            <ShieldAlert size={17} />
            <span>Biomechanics API unavailable: {biomechanicsError}</span>
          </div>
        )}

        {!biomechanics && !biomechanicsError && (
          <div className="empty-state-box">Loading biomechanics research features…</div>
        )}

        {biomechanics && <>
          <div className="biomechanics-status-grid">
            <div className="kpi-tile">
              <span className="kpi-tile-label">Research videos</span>
              <span className="kpi-tile-value lime">{biomechanics.total_videos}</span>
              <span className="kpi-tile-sub">Offline benchmark clips</span>
            </div>
            <div className="kpi-tile">
              <span className="kpi-tile-label">Player mapping</span>
              <span className="kpi-tile-value amber">NOT ESTABLISHED</span>
              <span className="kpi-tile-sub">Identity linkage not verified</span>
            </div>
            <div className="kpi-tile">
              <span className="kpi-tile-label">Injury predictions</span>
              <span className="kpi-tile-value amber">UNAVAILABLE</span>
              <span className="kpi-tile-sub">No validated prediction output</span>
            </div>
          </div>

          <div className="biomechanics-warning">
            <ShieldAlert size={17} />
            <span>
              Video identities and timestamps are not yet linked to GPS/IMU sessions.
              Angular velocity and acceleration may contain outliers. These measurements
              are not clinical assessments or injury-risk scores.
            </span>
          </div>

          <div className="biomechanics-video-grid">
            {biomechanics.videos.map((video, index) => {
              const filename = String(video.video ?? video.filename ?? `Research clip ${index + 1}`);
              const metrics = Object.entries(video).filter(
                ([key]) => key !== 'video' && key !== 'filename'
              );
              return (
                <article className="biomechanics-video-card" key={filename}>
                  <div className="biomechanics-video-title">
                    <span>CLIP {String(index + 1).padStart(2, '0')}</span>
                    <strong>{filename}</strong>
                  </div>
                  <div className="biomechanics-metric-grid">
                    {metrics.map(([key, value]) => (
                      <div className="biomechanics-metric" key={key}>
                        <span>{key.replaceAll('_', ' ')}</span>
                        <strong>
                          {typeof value === 'number'
                            ? Number.isFinite(value) ? value.toFixed(2) : '—'
                            : value == null ? '—' : String(value)}
                        </strong>
                      </div>
                    ))}
                  </div>
                </article>
              );
            })}
          </div>
          <p className="biomechanics-description">
            API status: {biomechanics.status} · Module: {biomechanics.module}
          </p>
        </>}
      </section>

    </div>
  );
}
