import {expect,it} from 'vitest';
import {pairedPerformance} from './performanceChart';
const row=(arm:string,duration_ms:number,extra={})=>({arm,duration_ms,case_id:'a',prompt:'same question',status:'uncertain',...extra});
const run=(rows:any[],extra={})=>({id:'benchmark-1',mode:'live',status:'completed',rows,...extra});
it('pairs actual latencies including uncertain outcomes from the same benchmark case',()=>{
 expect(pairedPerformance([run([row('fixed',250),row('adaptive',10)])],'live')).toEqual([{name:'benchm · a',adaptive:10,fixed:250}]);
});
it('never pairs different runs, questions, modes, ambiguous cases or simulated values',()=>{
 for(const runs of [[run([row('adaptive',10)]),run([row('fixed',20)],{id:'other'})],[run([row('adaptive',10),row('fixed',20,{prompt:'different'})])],[run([row('adaptive',10),row('fixed',20)],{mode:'sandbox'})],[run([row('adaptive',10),row('fixed',20,{simulated:true})])],[run([row('adaptive',10),row('fixed',NaN)])],[run([row('adaptive',10),row('fixed',20),row('fixed',30)])]])expect(pairedPerformance(runs,'live')).toEqual([]);
});
