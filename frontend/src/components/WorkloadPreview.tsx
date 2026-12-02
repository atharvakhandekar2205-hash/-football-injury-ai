import { useEffect, useState } from 'react';
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { apiFetch, type WorkloadAnalyticsResponse } from '../api/client';

interface Props {
  onOpenWorkload?: () => void;
}

export function WorkloadPreview({ onOpenWorkload }: Props) {
  const [weekly, setWeekly] = useState<WorkloadAnalyticsResponse['weekly_summary']>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    let active = true;
    apiFetch<WorkloadAnalyticsResponse>('/api/capstone/workload/analytics')
      .then((res) => {
        if (active) setWeekly(res.weekly_summary);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : 'Unable to load workload trend');
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  if (loading) {
    return <div className="loading-box">Loading real weekly GPS distance trend…</div>;
  }

  if (error) {
    return <div className="empty-state-box">Could not load workload trend: {error}</div>;
  }

  if (weekly.length === 0) {
    return <div className="empty-state-box">No weekly workload summaries available.</div>;
  }

  return (
    <div className="workload-preview">
      <div className="chart-legend">
        <span>
          <i className="legend-blue" /> Squad weekly GPS distance (km)
        </span>
        {onOpenWorkload && (
          <button className="button-secondary" onClick={onOpenWorkload}>
            Open full analytics
          </button>
        )}
      </div>

      <div style={{ width: '100%', height: 185 }}>
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={weekly} margin={{ top: 8, right: 8, left: -12, bottom: 0 }}>
            <defs>
              <linearGradient id="overviewWorkloadFill" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#58a6ff" stopOpacity={0.32} />
                <stop offset="100%" stopColor="#58a6ff" stopOpacity={0.02} />
              </linearGradient>
            </defs>
            <CartesianGrid stroke="#223247" strokeDasharray="3 5" vertical={false} />
            <XAxis dataKey="week" tick={{ fill: '#7589a3', fontSize: 9 }} tickLine={false} minTickGap={22} />
            <YAxis tick={{ fill: '#7589a3', fontSize: 9 }} tickLine={false} axisLine={false} />
            <Tooltip
              contentStyle={{
                background: '#0e1929',
                border: '1px solid rgba(153,176,207,0.2)',
                borderRadius: 9,
                fontSize: 11,
                color: '#edf3ff',
              }}
            />
            <Area
              type="monotone"
              dataKey="total_distance_km"
              name="Weekly distance (km)"
              stroke="#58a6ff"
              strokeWidth={2.2}
              fill="url(#overviewWorkloadFill)"
            />
          </AreaChart>
        </ResponsiveContainer>
      </div>

      <div className="chart-disclaimer">
        Real GPS-derived external distance proxy across {weekly.length} ISO weeks (Jun–Dec 2020).
        Not a clinically validated internal load or injury score.
      </div>
    </div>
  );
}
