import { useCallback, useEffect, useState } from 'react';
import {
  Upload, RefreshCw, Video, CheckCircle2, Clock3, AlertTriangle,
  Activity, FileSpreadsheet, Play, Loader2
} from 'lucide-react';

type VideoRecord = {
  id: number;
  filename: string;
  player_name?: string;
  pose_estimation_status: string;
  validation_status: string;
  uploaded_at: string;
};

type Result = {
  status: string;
  total_frames: number;
  frames_with_pose: number;
  pose_detection_rate: number;
  landmark_columns: number;
};

const API = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';

export function VideoStudio() {
  const [videos, setVideos] = useState<VideoRecord[]>([]);
  const [selected, setSelected] = useState<number | null>(null);
  const [result, setResult] = useState<Result | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [player, setPlayer] = useState('');
  const [notes, setNotes] = useState('');
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState('');
  const [message, setMessage] = useState('');

  const loadVideos = useCallback(async () => {
    try {
      const r = await fetch(`${API}/api/video/list`);
      if (!r.ok) throw new Error(`API error ${r.status}`);
      const data = await r.json();
      setVideos(data.uploaded_videos || []);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not load videos');
    }
  }, []);

  const loadResult = useCallback(async (id: number) => {
    try {
      const r = await fetch(`${API}/api/video/${id}/results`);
      if (!r.ok) return;
      const data = await r.json();
      setResult(data.results || null);
      await loadVideos();
    } catch {
      // Poll again on next interval.
    }
  }, [loadVideos]);

  useEffect(() => { void loadVideos(); }, [loadVideos]);

  useEffect(() => {
    if (selected === null) return;
    void loadResult(selected);
    const timer = window.setInterval(() => void loadResult(selected), 2500);
    return () => window.clearInterval(timer);
  }, [selected, loadResult]);

  async function uploadVideo(e: React.FormEvent) {
    e.preventDefault();
    if (!file) {
      setError('Choose a video file first.');
      return;
    }
    setUploading(true);
    setError('');
    setMessage('');
    setResult(null);

    try {
      const body = new FormData();
      body.append('file', file);
      body.append('player_name', player);
      body.append('notes', notes);

      const response = await fetch(`${API}/api/video/upload`, {
        method: 'POST',
        body
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Upload failed');

      const id = data.video.id;
      setSelected(id);
      setMessage(`Video #${id} uploaded. MediaPipe processing has been queued.`);
      setFile(null);
      setPlayer('');
      setNotes('');
      const input = document.getElementById('video-file') as HTMLInputElement | null;
      if (input) input.value = '';
      await loadVideos();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Upload failed');
    } finally {
      setUploading(false);
    }
  }

  const completed = videos.filter(v => v.pose_estimation_status === 'completed').length;
  const processing = videos.filter(v =>
    ['pending', 'processing'].includes((v.pose_estimation_status || '').toLowerCase())
  ).length;
  const failed = videos.filter(v => v.pose_estimation_status === 'failed').length;

  const statusLabel = (status: string) => {
    const s = (status || 'pending').toLowerCase();
    if (s === 'completed') return 'COMPLETED';
    if (s === 'processing') return 'PROCESSING';
    if (s === 'failed') return 'FAILED';
    return 'QUEUED';
  };

  return (
    <div className="page-content video-studio">
      <section className="page-heading">
        <div>
          <div className="eyebrow"><span className="eyebrow-line" /> COMPUTER VISION</div>
          <h1>Video <em>analysis studio</em></h1>
          <p>Upload football footage and review MediaPipe pose estimation outputs.</p>
        </div>
        <button className="button-primary" onClick={() => void loadVideos()}>
          <RefreshCw size={15}/> Refresh
        </button>
      </section>

      <section className="video-stat-grid">
        <div className="video-stat"><Video/><span>Videos uploaded</span><strong>{videos.length}</strong></div>
        <div className="video-stat"><CheckCircle2/><span>Pose completed</span><strong>{completed}</strong></div>
        <div className="video-stat"><Clock3/><span>Queued / processing</span><strong>{processing}</strong></div>
        <div className="video-stat"><AlertTriangle/><span>Failed</span><strong>{failed}</strong></div>
      </section>

      <section className="video-layout">
        <div className="surface-card video-upload-card">
          <div className="card-heading">
            <div><span className="section-overline">NEW ANALYSIS</span><h3>Upload match footage</h3>
            <p>MP4, MOV, AVI or WEBM · Maximum 200 MB</p></div>
            <Upload size={21}/>
          </div>
          <form onSubmit={uploadVideo} className="video-upload-form">
            <label className="video-dropzone" htmlFor="video-file">
              <Upload size={28}/>
              <strong>{file ? file.name : 'Choose a video file'}</strong>
              <span>{file ? `${(file.size / 1024 / 1024).toFixed(2)} MB` : 'Select footage from your computer'}</span>
              <input id="video-file" type="file" accept="video/mp4,video/quicktime,video/x-msvideo,video/webm,.mp4,.mov,.avi,.webm"
                onChange={e => setFile(e.target.files?.[0] || null)}/>
            </label>
            <label>Player name <input value={player} onChange={e => setPlayer(e.target.value)} placeholder="Optional player identifier"/></label>
            <label>Notes <textarea value={notes} onChange={e => setNotes(e.target.value)} placeholder="Session, drill or movement notes"/></label>
            <button className="button-primary video-submit" type="submit" disabled={uploading || !file}>
              {uploading ? <><Loader2 className="spin" size={16}/> Uploading…</> : <><Play size={16}/> Upload and analyse</>}
            </button>
          </form>
          {message && <div className="video-message success"><CheckCircle2 size={17}/>{message}</div>}
          {error && <div className="video-message error"><AlertTriangle size={17}/>{error}</div>}
        </div>

        <div className="surface-card video-results-card">
          <div className="card-heading">
            <div><span className="section-overline">POSE ESTIMATION</span><h3>Analysis result</h3>
            <p>Live status updates from the processing worker.</p></div>
            <Activity size={21}/>
          </div>
          {!selected ? <div className="video-empty">Select an uploaded video to inspect its results.</div> :
            <div className="video-result-content">
              <div className="video-selected">Selected video <strong>#{selected}</strong></div>
              {result ? <>
                <div className="video-result-grid">
                  <div><span>Total frames</span><strong>{result.total_frames}</strong></div>
                  <div><span>Frames with pose</span><strong>{result.frames_with_pose}</strong></div>
                  <div><span>Detection rate</span><strong>{(result.pose_detection_rate * 100).toFixed(1)}%</strong></div>
                  <div><span>Landmark columns</span><strong>{result.landmark_columns}</strong></div>
                </div>
                <div className="video-downloads">
                  <a href={`${API}/api/video/${selected}/annotated`} target="_blank" rel="noreferrer"><Play size={16}/> Annotated video</a>
                  <a href={`${API}/api/video/${selected}/landmarks`} target="_blank" rel="noreferrer"><FileSpreadsheet size={16}/> Landmark CSV</a>
                </div>
              </> : <div className="video-wait"><Loader2 className="spin"/><span>Waiting for MediaPipe results… This panel refreshes automatically.</span></div>}
            </div>}
        </div>
      </section>

      <section className="surface-card video-table-card">
        <div className="card-heading">
          <div><span className="section-overline">VIDEO LIBRARY</span><h3>Uploaded footage</h3>
          <p>Select a record to view its processing results.</p></div>
          <span className="live-badge"><span/> LIVE API</span>
        </div>
        {videos.length === 0 ? <div className="video-empty">No uploaded videos yet.</div> :
          <div className="video-table-wrap"><table className="video-table">
            <thead><tr><th>Video</th><th>Player</th><th>Uploaded</th><th>Pose status</th><th>Action</th></tr></thead>
            <tbody>{videos.map(v => <tr key={v.id}>
              <td><strong>{v.filename}</strong><small>Video #{v.id}</small></td>
              <td>{v.player_name || '—'}</td>
              <td>{v.uploaded_at || '—'}</td>
              <td><span className={`video-status ${statusLabel(v.pose_estimation_status).toLowerCase()}`}>{statusLabel(v.pose_estimation_status)}</span></td>
              <td><button className="video-select-btn" onClick={() => setSelected(v.id)}>View results</button></td>
            </tr>)}</tbody>
          </table></div>}
        <div className="video-disclaimer">Pose landmarks are movement-analysis outputs, not a validated injury diagnosis or injury-risk prediction.</div>
      </section>
    </div>
  );
}
