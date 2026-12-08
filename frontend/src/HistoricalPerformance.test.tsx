// @vitest-environment jsdom
import {expect,it} from 'vitest';
import {historicalPerformance} from './HistoricalPerformance';
const row=(arm:string,duration_ms:number,correct:boolean,extra={})=>({case_id:'a',prompt:'same',expected_answer:42,arm,duration_ms,correct,status:'completed',...extra});
const run=(rows:any[],extra={})=>({id:'one',mode:'live',started:100,rows,...extra});
it('calculates every comparison metric from the same matching records',()=>{
 const result=historicalPerformance([run([row('adaptive',10,true),row('fixed',20,false),row('adaptive',30,false,{case_id:'b'}),row('fixed',60,true,{case_id:'b'}),row('adaptive',900,true,{case_id:'unpaired'})])],'live');
 expect(result.points).toHaveLength(2);expect(result.adaptiveMedian).toBe(20);expect(result.fixedMedian).toBe(40);expect(result.improvement).toBe(.5);expect(result.adaptiveAccuracy).toBe(.5);expect(result.fixedAccuracy).toBe(.5);
});
it('never combines runs, mismatched questions, simulated results or missing latency',()=>{
 const result=historicalPerformance([run([row('adaptive',10,true)]),run([row('fixed',20,true)],{id:'two'}),run([row('adaptive',1,true),row('fixed',2,true,{prompt:'different'})]),run([row('adaptive',1,true),row('fixed',2,true,{simulated:true})]),run([row('adaptive',1,true),row('fixed',null as any,true)])],'live');
 expect(result.points).toHaveLength(0);expect(result.adaptiveAccuracy).toBeNull();expect(result.improvement).toBeNull();
});
it('retains failed executions, repeated attempts and unknown accuracy honestly',()=>{
 const result=historicalPerformance([run([row('adaptive',1,false,{status:'failed'}),row('fixed',10,false,{status:'stopped'}),row('adaptive',2,true),row('fixed',8,undefined as any)])],'live');
 expect(result.points).toHaveLength(2);expect(result.fixedAccuracy).toBeNull();expect(result.points[0].fixedRecord.status).toBe('stopped');expect(result.points[0].date).toBe(100);
 expect(historicalPerformance([run([row('adaptive',1,true),row('fixed',2,true)],{mode:'sandbox'})],'sandbox').points).toHaveLength(0);
});
