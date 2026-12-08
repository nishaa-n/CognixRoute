type Data=Record<string,any>;
const label=(value:unknown)=>typeof value==='string'?value.replaceAll('_',' '):'Unavailable';
const percent=(value:unknown)=>typeof value==='number'&&Number.isFinite(value)?`${(value*100).toFixed(2)}%`:'Unavailable';
const score=(value:unknown)=>typeof value==='number'&&Number.isFinite(value)?value.toFixed(4):'Unavailable';
function Rows({rows}:{rows:[string,unknown][]}){return <dl className="learning-metric-list">{rows.map(([name,value])=><div className="learning-metric-row" key={name}><dt>{name}</dt><dd>{value==null?'Unavailable':String(value)}</dd></div>)}</dl>;}
export function LearningModelCards({model,routing,providerMode,mode,monitor}:{model:Data;routing:Data;providerMode:string;mode:string;monitor?:Data|null}){
 const candidate=routing.candidate?.provider_mode && routing.candidate.provider_mode!==providerMode?null:routing.candidate;
 const active=routing.active?.provider_mode && routing.active.provider_mode!==providerMode?null:routing.active;
 const local=monitor?.local_calibration ?? (mode==='live'?routing.provider_calibration?.LOCAL_ONLY:null);
 const selected=monitor?.selected_calibration ?? (mode==='live'?routing.provider_calibration?.[providerMode]:null);
 const training=monitor?.steps?.fit?.status;
 const evaluation=monitor?.steps?.evaluate?.status;
 return <div className="learning-model-grid learning-monitor-cards">
  <section className="panel learning-model-card" aria-label="Intent classification model"><h2>Intent Classification</h2><Rows rows={[
   ['Model status',model.loaded===true?'Loaded':model.loaded===false?'Not loaded':'Unavailable'],['Classification accuracy',percent(model.heldout?.accuracy)],['F1 score',score(model.heldout?.macro_f1)],
  ]}/>{routing.offline_candidate&&<small>Offline candidate: {routing.offline_candidate.status} · {routing.offline_candidate.deployment_eligible?"Deployment eligible":"Not deployment eligible"}. {routing.offline_candidate.pending_review_labels} labels pending review.</small>}</section>
  <section className="panel learning-model-card" aria-label="Routing policy"><h2>Routing Policy</h2><Rows rows={[
   ['Training status',training && training!=='Completed'?training:candidate?'Trained':training||'Pending'],['Evaluation status',evaluation|| (candidate?.heldout?'Completed':'Pending')],['Active policy',active?active.version||'Active':'Heuristic'],
  ]}/></section>
  <section className="panel learning-model-card" aria-label="Confidence calibration"><h2>Confidence Calibration</h2><Rows rows={[
   ['Local calibration status',local?label(local.status):'Unavailable'],['Selected provider calibration status',selected?label(selected.status):'Unavailable'],
  ]}/>{selected?.status!=='active'&&<small className="learning-calibration-reason">{monitor?.calibration_reason || selected?.reason || selected?.limitations || (mode==='sandbox'?'Live provider calibration does not apply to Sandbox.':'No validated calibration for this provider profile.')}</small>}</section>
 </div>;
}
