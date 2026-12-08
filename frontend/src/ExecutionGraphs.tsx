import {removedImageCase} from './benchmarkEligibility';
import {useState} from 'react';
import {useQuery} from '@tanstack/react-query';
import {LineChart,Line,CartesianGrid,XAxis,YAxis,Tooltip,ResponsiveContainer} from 'recharts';
import {api,ms} from './api';
import {Response} from './Response';
type Data=Record<string,any>;
const finite=(n:any)=>typeof n==='number'&&Number.isFinite(n)&&n>=0;
export function normalExecutions(rows:Data[],benchmarks:Data[]=[]){
 const benchmarkIds=new Set(benchmarks.flatMap(b=>(b.rows||[]).map((r:Data)=>r.trace_id)));
 return rows.filter(r=>!r.legacy&&!r.baseline&&!r.evaluation_only&&!r.simulated&&!benchmarkIds.has(r.id));
}
export function overviewPoints(rows:Data[],benchmarks:Data[]=[]){
 return normalExecutions(rows,benchmarks).filter(r=>r.status==='completed'&&finite(r.duration_ms)).slice().reverse().map((r,i)=>({name:String(i+1),adaptive:r.duration_ms,id:r.id}));
}
const operations:Record<string,string>={synthesize:'Model execution',compose:'Response generation',verify:'Confidence verification',calculate:'Calculator',retrieve:'Document retrieval',convert:'Unit conversion',csv_analyze:'CSV analysis',vision:'Image processing',audio:'Audio processing'};
export function stagePoints(trace:Data){
 const points:Data[]=[];
 for(const event of trace.events||[]){
  if(event.request_id&&event.request_id!==trace.id||!finite(event.elapsed_ms))continue;
  let name='',duration:any=event.duration_ms;
  if(event.event==='analysis'){name='Complexity estimation';duration=event.duration_ms??event.elapsed_ms;}
  if(event.event==='plan')name='Routing';
  if(event.event==='escalation')name='Escalation';
  if(event.event==='node_finished'&&event.node&&!['skipped','queued','pending'].includes(event.node.status)){
   name=operations[event.node.operation]||event.node.operation?.replaceAll('_',' ')||'Execution';
   duration=event.node.duration_ms;
  }
  if(event.event==='done'){name='Execution finished';duration=points.length?event.elapsed_ms-points[points.length-1].elapsed:null;}
  if(name)points.push({name,elapsed:event.elapsed_ms,duration:finite(duration)?duration:null,status:event.node?.status||event.trace?.status||event.event});
 }
 return points;
}
export function benchmarkPoints(run:Data){
 const groups=new Map<string,Record<string,Data[]>>();
 for(const row of (run.rows||[]).filter((r:Data)=>!removedImageCase(r))){
  if(row.simulated||!['adaptive','fixed'].includes(row.arm))continue;
  const key=JSON.stringify([row.case_id,row.prompt]);if(!groups.has(key))groups.set(key,{adaptive:[],fixed:[]});groups.get(key)![row.arm].push(row);
 }
 const points:Data[]=[];
 for(const arms of groups.values())for(let i=0;i<Math.max(arms.adaptive.length,arms.fixed.length);i++){
  const a=arms.adaptive[i],f=arms.fixed[i],row=a||f;
  points.push({name:row.case_id+(i?' · attempt '+(i+1):''),adaptive:finite(a?.duration_ms)?a.duration_ms:null,fixed:finite(f?.duration_ms)?f.duration_ms:null,adaptiveStatus:a?.status||'Pending',fixedStatus:f?.status||'Pending'});
 }
 return points;
}
export function ExecutionStageGraph({trace}:{trace:Data}){
 const points=stagePoints(trace);
 return <section className="execution-stage-monitor"><h3>Execution performance</h3>{trace.simulated?<small>Sandbox simulation · no actual execution performance chart.</small>:points.length?<div className="chart execution-stage-chart"><ResponsiveContainer width="100%" height="100%"><LineChart data={points}><CartesianGrid stroke="#243147"/><XAxis dataKey="name" interval={0} tick={{fontSize:10}} height={55}/><YAxis unit=" ms" width={90} tickMargin={8}/><Tooltip contentStyle={{background:'var(--panel)',border:'1px solid var(--border)'}} content={({active,payload}:any)=>active&&payload?.length?<div className="graph-tooltip"><b>{payload[0].payload.name}</b><div>Cumulative: {ms(payload[0].payload.elapsed)}</div><div>Stage duration: {payload[0].payload.duration==null?'Not separately recorded':ms(payload[0].payload.duration)}</div><small>{payload[0].payload.status}</small></div>:null}/><Line dataKey="elapsed" name="Adaptive pipeline" stroke="#3b82f6" dot={{r:3}} isAnimationActive={false}/></LineChart></ResponsiveContainer></div>:<small>No execution-stage timing data available.</small>}</section>;
}
export function BenchmarkLatencyGraph({run,runs=[],dataset}:{run:Data;runs?:Data[];dataset?:string}){
 const [selected,setSelected]=useState('');
 const choices=[run,...runs.filter(r=>r.id!==run.id)].filter(r=>!dataset||r.dataset===dataset);
 const current=choices.find(r=>r.id===selected)||choices[0]||{rows:[]};
 const points=benchmarkPoints(current);
 return <div>{choices.length>1&&<label>Performance graph run<select aria-label="Performance graph run" value={current.id} onChange={e=>setSelected(e.target.value)}>{choices.map(r=><option key={r.id} value={r.id}>{r.dataset} · {r.id.slice(0,8)} · {r.status}</option>)}</select></label>}<div className="chart-legend"><i className="blue-dot"/>Adaptive pipeline<i className="purple-dot"/>Fixed baseline<span>Milliseconds</span></div>{points.length?<div className="chart"><ResponsiveContainer width="100%" height="100%"><LineChart data={points}><CartesianGrid stroke="#243147"/><XAxis dataKey="name" height={45} label={{value:'Benchmark test case',position:'insideBottom',offset:-2,fontSize:11}}/><YAxis unit=" ms" width={90} tickMargin={8}/><Tooltip contentStyle={{background:'var(--panel)',border:'1px solid var(--border)'}} formatter={(value:any,name:any,item:any)=>[ms(Number(value))+' · '+item.payload[name==='Adaptive pipeline'?'adaptiveStatus':'fixedStatus'],name]}/>{['adaptive','fixed'].map(arm=><Line key={arm} dataKey={arm} name={arm==='adaptive'?'Adaptive pipeline':'Fixed baseline'} stroke={arm==='adaptive'?'#3b82f6':'#a78bfa'} connectNulls={false} isAnimationActive={false} dot={(props:any)=>{const status=props.payload[arm+'Status'];return props.cy==null||props.value==null?<g key={props.key}/>:<circle key={props.key} cx={props.cx} cy={props.cy} r={status==='completed'?3:5} fill={arm==='adaptive'?'#3b82f6':'#a78bfa'} stroke={status==='completed'?'none':'#ffb454'}><title>{status}</title></circle>;}}/>)}</LineChart></ResponsiveContainer></div>:<p>No actual benchmark latency records available.</p>}<small>All recorded outcomes retained; outlined points indicate a non-completed execution. Hover for status.</small></div>;
}
export function SavedExecutionGraph({row}:{row:Data}){
 const [open,setOpen]=useState(false);
 const query=useQuery({queryKey:['execution-stage-history',row.id],queryFn:()=>api('/runs/'+row.id),enabled:open});
 return <details onToggle={e=>setOpen(e.currentTarget.open)}><summary>{row.prompt} · {row.status}</summary>{open&&<><Response text={row.answer||row.termination||'No answer recorded.'}/>{query.data?<ExecutionStageGraph trace={query.data}/>:<small>{query.error?'Execution telemetry unavailable.':'Loading execution telemetry…'}</small>}</>}</details>;
}
