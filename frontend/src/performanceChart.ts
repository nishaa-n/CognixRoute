type Data=Record<string,any>;
const measured=(row:Data)=>typeof row.duration_ms==='number'&&Number.isFinite(row.duration_ms)&&row.duration_ms>=0&&!row.simulated;
/** Pair only identical cases within the same benchmark run, never unrelated trace indices. */
export function pairedPerformance(runs:Data[],mode:string){
 const points:Data[]=[];
 for(const run of [...runs].reverse()){
  if(run.mode!==mode||run.status!=='completed')continue;
  const cases=new Map<string,Data[]>();
  for(const row of run.rows||[]){
   if(!['adaptive','fixed'].includes(row.arm)||!row.case_id)continue;
   const key=JSON.stringify([row.case_id,row.prompt]);
   cases.set(key,[...(cases.get(key)||[]),row]);
  }
  for(const rows of cases.values()){
   const adaptive=rows.filter(r=>r.arm==='adaptive'),fixed=rows.filter(r=>r.arm==='fixed');
   if(adaptive.length!==1||fixed.length!==1||!measured(adaptive[0])||!measured(fixed[0]))continue;
   points.push({name:run.id.slice(0,6)+' · '+adaptive[0].case_id,adaptive:adaptive[0].duration_ms,fixed:fixed[0].duration_ms});
  }
 }
 return points.slice(-30);
}
