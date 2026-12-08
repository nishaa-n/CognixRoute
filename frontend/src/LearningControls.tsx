import {useState} from 'react';
import {api} from './api';
type Data=Record<string,any>;
const STEPS=[['collect','Collect Observations'],['fit','Train Routing Policy'],['evaluate','Evaluate Policy'],['activate','Activate Validated Policy'],['calibrate','Calibrate Confidence']];
export function LearningControls({steps,mode,providerMode,refresh}:{steps:Data;mode:string;providerMode:string;refresh:()=>Promise<unknown>}){
 const [pending,setPending]=useState<string|null>(null),[errors,setErrors]=useState<Data>({});
 async function execute(step:string){
  if(step==='collect'&&mode==='live'&&!window.confirm('Collecting live observations executes real provider requests and consumes quota. Continue?'))return;
  setPending(step);setErrors(v=>({...v,[step]:null}));
  try{await api('/learning/'+step+'?mode='+mode+'&provider_mode='+providerMode,{});await refresh();}
  catch(error){setErrors(v=>({...v,[step]:(error as Error).message}));try{await refresh();}catch{/* Connection state is handled by the monitor. */}}
  finally{setPending(null);}
 }
 return <section className="panel learning-controls"><h2>Learning Controls</h2><ol className="learning-steps compact-learning-steps">{STEPS.map(([id,name],index)=>{
  const data=steps[id]||{},status=data.status==='Running'?'Running':pending===id?'Pending':errors[id]?(data.status==='Blocked'?'Blocked':'Failed'):data.status||'Pending';
  const measurable=typeof data.progress_percent==='number';
  return <li key={id}><div className="learning-step-copy"><small className="learning-step-number">STEP {index+1}</small><h3>{name}</h3><span className={'learning-operation-status status-'+status.toLowerCase()}>{status}</span>
   {measurable&&<div className="learning-step-progress"><progress value={data.done} max={data.total} aria-label={name+' progress'}/><small>{data.done} / {data.total} · {data.progress_percent}%</small></div>}
   {(status==='Blocked'||status==='Failed')&&<small className="learning-blocked-reason">{errors[id]||data.reason||'Waiting for prerequisites.'}</small>}
  </div><button disabled={!data.enabled||Boolean(pending)} onClick={()=>void execute(id)}>{name}</button></li>;
 })}</ol></section>;
}
