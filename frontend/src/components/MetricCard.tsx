import { ArrowUpRight, ArrowDownRight } from 'lucide-react';
import type { LucideIcon } from 'lucide-react';

interface MetricCardProps {
  label: string;
  value: string | number;
  detail: string;
  icon: LucideIcon;
  tone: 'blue' | 'red' | 'amber' | 'green';
  trend: string;
  loading: boolean;
  index: number;
}

export function MetricCard({ label, value, detail, icon: Icon, tone, trend, loading, index }: MetricCardProps) {
  return (
    <article className={`metric-card metric-${tone}`} style={{ animationDelay: `${index * 75}ms` }}>
      <div className="metric-card-top"><div className="metric-icon-wrap"><Icon size={19} strokeWidth={2} /></div><span className="metric-context">{trend}</span></div>
      <div className="metric-label">{label}</div>
      <div className="metric-number">{loading ? <span className="skeleton-number" /> : value}</div>
      <div className="metric-bottom"><span>{detail}</span><span className="metric-arrow">{tone === 'red' ? <ArrowUpRight size={14} /> : <ArrowDownRight size={14} />}</span></div>
      <div className="metric-accent" />
    </article>
  );
}
