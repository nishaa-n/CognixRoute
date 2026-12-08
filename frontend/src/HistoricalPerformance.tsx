import {removedImageCase} from './benchmarkEligibility';
import {LineChart,Line,CartesianGrid,XAxis,YAxis,Tooltip,ResponsiveContainer} from 'recharts';
import {money,ms,pct} from './api';
type Data=Record<string,any>;
const measured=(r:Data)=>!r.simulated&&typeof r.duration_ms==='number'&&Number.isFinite(r.duration_ms)&&r.duration_ms>=0;
export function historicalPerformance(runs:Data[],mode:string){
 const points:Data[]=[];
 for(const run of [...runs].sort((a,b)=>(a.started||0)-(b.started||0))){
  if(run.mode!==mode||run.mode!=='live')continue;
  const groups=new Map<string,Record<string,Data[]>>();
  for(const row of run.rows||[]){
   if(removedImageCase(row)||!row.case_id||!['adaptive','fixed'].includes(row.arm))continue;
   const key=JSON.stringify([row.case_id,row.prompt,row.expected_answer]);
   if(!groups.has(key))groups.set(key,{adaptive:[],fixed:[]});
   groups.get(key)![row.arm].push(row);
  }
  for(const arms of groups.values())for(let i=0;i<Math.min(arms.adaptive.length,arms.fixed.length);i++){
   const a=arms.adaptive[i],f=arms.fixed[i];if(!measured(a)||!measured(f))continue;
   points.push({name:String(points.length+1),adaptive:a.duration_ms,fixed:f.duration_ms,adaptiveRecord:a,fixedRecord:f,date:run.started,caseId:a.case_id,runId:run.id,fx:run.exchange_rate});
  }
 }
 const median=(values:number[])=>{const v=values.slice().sort((a,b)=>a-b),i=Math.floor(v.length/2);return v.length?(v.length%2?v[i]:(v[i-1]+v[i])/2):null;};
 const adaptiveMedian=median(points.map(p=>p.adaptive)),fixedMedian=median(points.map(p=>p.fixed));
 const accuracy=(key:string)=>points.length&&points.every(p=>typeof p[key].correct==='boolean')?points.filter(p=>p[key].correct).length/points.length:null;
 return {points,adaptiveMedian,fixedMedian,improvement:fixedMedian!=null&&fixedMedian>0&&adaptiveMedian!=null?(fixedMedian-adaptiveMedian)/fixedMedian:null,adaptiveAccuracy:accuracy('adaptiveRecord'),fixedAccuracy:accuracy('fixedRecord')};
}
export function HistoricalPerformance({runs,mode}:{runs:Data[];mode:string}){
 const result=historicalPerformance(runs,mode),{points}=result;
 return <section className="panel latency-panel"><div className="panel-heading"><div><h2>Historical Performance Comparison</h2><p>Matched recorded benchmark requests · actual end-to-end latency</p></div><span className="tag neutral">HISTORICAL PERFORMANCE</span></div>
 <small>Removed image cases are excluded from this comparison; historical records are retained.</small><div className="chart-legend"><i className="blue-dot"/>Adaptive pipeline<i className="purple-dot"/>Fixed pipeline<span>Milliseconds</span></div>
 {points.length?<div className="chart"><ResponsiveContainer width="100%" height="100%"><LineChart data={points}><CartesianGrid strokeDasharray="3 5" vertical={false} stroke="#243147"/><XAxis dataKey="name" height={45} label={{value:'Historical execution number',position:'insideBottom',offset:-2,fontSize:11}}/><YAxis unit=" ms" width={90} tickMargin={8}/><Tooltip content={({active,payload}:any)=>{
  if(!active||!payload?.length)return null;const p=payload[0].payload;
  return <div className="graph-tooltip"><b>Execution {p.name} · {p.caseId}</b><div>Execution date (benchmark start): {p.date?new Date(p.date*1000).toLocaleString():'Unavailable'}</div>{['adaptive','fixed'].map(arm=>{const r=p[arm+'Record'];return <div key={arm} style={{color:arm==='adaptive'?'#3b82f6':'#a78bfa'}}><b>{arm==='adaptive'?'Adaptive':'Fixed'}</b><div>Latency: {ms(r.duration_ms)} · Tokens: {r.tokens??'Unavailable'}</div><div>Estimated API cost: {money(r.cost,undefined,p.fx)}</div><div>Status: {r.status||'Unavailable'}</div></div>;})}</div>;
 }}/><Line dataKey="adaptive" name="Adaptive pipeline" stroke="#3b82f6" dot={{r:2}} isAnimationActive={false}/><Line dataKey="fixed" name="Fixed pipeline" stroke="#a78bfa" dot={{r:2}} isAnimationActive={false}/></LineChart></ResponsiveContainer></div>:<div className="empty"><h3>No comparable historical data</h3><p>No saved matching Adaptive and Fixed benchmark executions are available for this workspace.</p></div>}
 <div className="chart-footer historical-comparison-metrics">{[
 ['Adaptive median latency',ms(result.adaptiveMedian)],['Fixed median latency',ms(result.fixedMedian)],['Latency improvement',pct(result.improvement)],['Adaptive accuracy',pct(result.adaptiveAccuracy)],['Fixed accuracy',pct(result.fixedAccuracy)],['Total compared executions',`${points.length*2} (${points.length} matched pairs)`],
 ].map(([label,value])=><span key={label}>{label} <b>{value}</b></span>)}</div></section>;
}
