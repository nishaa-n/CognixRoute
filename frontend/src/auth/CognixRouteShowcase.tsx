import { FileInput, Search, Network, Cpu, ShieldCheck, MessageSquare, ArrowRight } from "lucide-react";
import { RoutingVisualization } from "./RoutingVisualization";
export interface ShowcaseProps {brandName?:string;}
export function CognixBrandIcon() {
  return (
    <div className="cr-brand-badge" aria-hidden="true">
      <img src="/cognixroute-mark.svg" width="36" height="36" className="cr-brand-svg" alt="" />
    </div>
  );
}

export function CognixRouteShowcase({brandName="CognixRoute"}:ShowcaseProps){
 return <section className="cr-landing-showcase" aria-label="CognixRoute architecture overview">
  <div className="cr-brand-lockup"><CognixBrandIcon/><div><div className="cr-brand-title">{brandName}</div><div className="cr-brand-sub">COGNITIVE INTELLIGENCE &amp; EXECUTION</div></div></div>
  <div className="cr-landing-heading"><span className="cr-eyebrow">SELF-OPTIMIZING ADAPTIVE AI</span><h1>Intelligence that adapts.<br/><span>Execution that optimizes.</span></h1><p>A self-optimizing AI inference architecture that intelligently selects models and tools, verifies responses, and optimizes accuracy, latency and computational cost.</p></div>
  <RoutingVisualization/>
  <ol className="cr-concept-workflow" aria-label="Conceptual request workflow">{[{label:'Input',Icon:FileInput},{label:'Analyze',Icon:Search},{label:'Route',Icon:Network},{label:'Execute',Icon:Cpu},{label:'Verify',Icon:ShieldCheck},{label:'Respond',Icon:MessageSquare}].map(({label,Icon},i)=><li key={label} style={{animationDelay:`${i}s`}}><Icon className="cr-workflow-icon" size={17}/><span>{label}</span>{i<5&&<ArrowRight className="cr-workflow-arrow" size={11} aria-hidden="true"/>}</li>)}</ol>
 </section>;
}
