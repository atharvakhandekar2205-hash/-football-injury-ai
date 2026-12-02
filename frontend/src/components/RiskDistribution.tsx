import type { DashboardData } from '../App';

interface Props { data: DashboardData | null; loading: boolean }

export function RiskDistribution({ data, loading }: Props) {
  if (!loading && data && !data.risk_categories_available) {
    return (
      <div style={{
        minHeight: 170,
        display: 'flex',
        flexDirection: 'column',
        justifyContent: 'center',
        alignItems: 'center',
        textAlign: 'center',
        gap: 10,
        color: '#aab8ca'
      }}>
        <strong style={{ color: '#f0c36b' }}>
          Injury predictions not available
        </strong>
        <span>
          GPS/IMU data is connected. Validated injury labels and a trained
          prediction model are still required.
        </span>
      </div>
    );
  }

  const items = [
    { label: 'High risk', value: data?.high_risk_players ?? 0, color: '#ff6680', className: 'high' },
    { label: 'Moderate risk', value: data?.moderate_risk_players ?? 0, color: '#ffbd66', className: 'moderate' },
    { label: 'Low risk', value: data?.low_risk_players ?? 0, color: '#b9f36b', className: 'low' },
  ];
  const total = items.reduce((sum, item) => sum + item.value, 0);
  let offset = 0;
  const segments = items.map((item) => {
    const percentage = total > 0 ? (item.value / total) * 100 : 0;
    const segment = { ...item, percentage, offset };
    offset += percentage;
    return segment;
  });

  return (
    <div className="risk-visual-layout">
      <div className="donut-wrap">
        <svg viewBox="0 0 180 180" role="img" aria-label="Injury risk category distribution">
          <circle cx="90" cy="90" r="66" fill="none" stroke="#26354a" strokeWidth="15" />
          {!loading && segments.map((segment) => <circle key={segment.label} cx="90" cy="90" r="66" fill="none" stroke={segment.color} strokeWidth="15" strokeDasharray={`${segment.percentage * 4.147} ${414.7 - segment.percentage * 4.147}`} strokeDashoffset={-segment.offset * 4.147} transform="rotate(-90 90 90)" strokeLinecap="butt" />)}
        </svg>
        <div className="donut-center"><strong>{loading ? '—' : total}</strong><span>PLAYERS</span></div>
      </div>
      <div className="risk-legend">{segments.map((segment) => <div className="risk-legend-row" key={segment.label}><div className="risk-legend-name"><i style={{ background: segment.color }} /><span>{segment.label}</span></div><div className="risk-legend-value"><strong>{loading ? '—' : segment.value}</strong><small>{loading ? '—' : `${segment.percentage.toFixed(0)}%`}</small></div><div className="legend-track"><span style={{ width: `${loading ? 0 : segment.percentage}%`, background: segment.color }} /></div></div>)}</div>
    </div>
  );
}
