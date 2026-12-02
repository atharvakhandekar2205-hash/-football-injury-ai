import { useEffect, useState } from 'react';
const API = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';
type Row = { player_id: string; week_start: string; position: string; acute_chronic_load_ratio: number; hrv_ms: number; sleep_hours_mean: number; prior_injury_history: number; risk_probability: number; risk_category: string };
type Payload = { metrics: Record<string, string | number>; records: Row[]; label_source: string };
export function InjuryPrediction() {
  const [data, setData] = useState<Payload | null>(null);
  const [error, setError] = useState('');
  useEffect(() => { fetch(`${API}/api/injury/demo`).then(r => { if (!r.ok) throw new Error(`API ${r.status}`); return r.json(); }).then(setData).catch(e => setError(String(e))); }, []);
  return <div className="page-content section-page">
    <section className="section-hero-card"><div className="eyebrow">RISK INTELLIGENCE / RESEARCH MODE</div><h1>Injury risk <em>prediction</em></h1><p>Player-week risk estimates from a synthetic research benchmark. The existing dashboard layout and navigation remain unchanged.</p><div className="module-status"><span /> SYNTHETIC MODEL DEMO</div></section>
    <div className="surface-card" style={{padding:24, marginTop:22}}>
      <div className="placeholder-topline">MODEL EVALUATION · PLAYER-GROUPED HOLDOUT</div>
      {error && <p role="alert">Could not load injury model: {error}. Ensure the FastAPI backend is running.</p>}
      {!data && !error && <p>Loading model evaluation…</p>}
      {data && <><div style={{display:'grid',gridTemplateColumns:'repeat(auto-fit,minmax(130px,1fr))',gap:14,margin:'18px 0'}}>
        {[['AUROC',data.metrics.auroc],['AUPRC',data.metrics.auprc],['Accuracy',data.metrics.accuracy],['F1',data.metrics.f1_at_0_5],['Test rows',data.metrics.test_rows]].map(([label,value])=><div key={String(label)} style={{background:'rgba(255,255,255,.04)',padding:16,borderRadius:12}}><small>{label}</small><h2 style={{margin:'8px 0 0'}}>{value}</h2></div>)}
      </div><p style={{fontSize:12,opacity:.75}}>200 simulated players · 52 weeks · Player-grouped holdout · Synthetic label prevalence: {data.metrics.positive_prevalence}</p>
      <div style={{overflowX:'auto'}}><table style={{width:'100%',borderCollapse:'collapse',fontSize:13}}><thead><tr>{['Player','Week','Position','ACWR','HRV','Sleep','Prior injury','Risk','Category'].map(x=><th key={x} style={{textAlign:'left',padding:10,borderBottom:'1px solid rgba(255,255,255,.12)'}}>{x}</th>)}</tr></thead><tbody>{data.records.map(r=><tr key={`${r.player_id}-${r.week_start}`}>{[r.player_id,r.week_start,r.position,r.acute_chronic_load_ratio,r.hrv_ms,r.sleep_hours_mean,r.prior_injury_history,`${(r.risk_probability*100).toFixed(1)}%`,r.risk_category].map((v,i)=><td key={i} style={{padding:10,borderBottom:'1px solid rgba(255,255,255,.07)'}}>{v}</td>)}</tr>)}</tbody></table></div></>}
      <div style={{marginTop:18,padding:14,borderRadius:10,background:'rgba(220,170,60,.10)',fontSize:12,lineHeight:1.6}}>Research integrity: all injury labels and predictions shown here are synthetic simulations, not real medical records. This prototype is not clinically validated and must not be used for player selection, diagnosis or treatment.</div>
    </div>
  </div>;
}
