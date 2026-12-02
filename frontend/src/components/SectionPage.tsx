import { ArrowLeft, ArrowUpRight, LockKeyhole } from 'lucide-react';
import type { LucideIcon } from 'lucide-react';

interface SectionConfig { eyebrow: string; title: string; description: string; icon: LucideIcon; bullets: string[] }
interface Props { section: SectionConfig; searchQuery: string; onBack: () => void }

export function SectionPage({ section, searchQuery, onBack }: Props) {
  const Icon = section.icon;
  return (
    <div className="page-content section-page">
      <div className="section-back-row"><button className="back-button" onClick={onBack}><ArrowLeft size={15} /> Back to overview</button><span className="preview-label">MODULE PREVIEW</span></div>
      <section className="section-hero-card"><div className="section-icon-large"><Icon size={28} /></div><div className="eyebrow"><span className="eyebrow-line" /> {section.eyebrow}</div><h1>{section.title}</h1><p>{section.description}</p><div className="module-status"><span /> MODULE UNDER DEVELOPMENT</div></section>
      <section className="section-placeholder-grid"><article className="surface-card placeholder-main"><div className="placeholder-topline"><LockKeyhole size={16} /> IMPLEMENTATION CHECKLIST</div><h2>What this module will include</h2><div className="checklist">{section.bullets.map((bullet, index) => <div className="checklist-row" key={bullet}><span>{String(index + 1).padStart(2, '0')}</span><p>{bullet}</p></div>)}</div></article><article className="surface-card placeholder-side"><div className="placeholder-topline">WORKSPACE CONTEXT</div><div className="side-stat"><strong>In progress</strong><span>Development status</span></div><div className="side-stat"><strong>FastAPI</strong><span>Current backend</span></div><div className="side-stat"><strong>Research prototype</strong><span>Project environment</span></div><div className="side-callout">This screen is a navigation-ready module shell. It does not imply that the underlying analysis pipeline is already implemented.</div></article></section>
      {searchQuery.trim() && <div className="search-feedback">Search entered: “{searchQuery}”. Search indexing will be connected when player and dataset records are available.</div>}
      <div className="section-next-link">Continue building this module <ArrowUpRight size={15} /></div>
    </div>
  );
}
