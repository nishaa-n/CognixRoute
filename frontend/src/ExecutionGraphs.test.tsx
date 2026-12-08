// @vitest-environment jsdom
import {expect,it} from 'vitest';
import {overviewPoints,stagePoints,benchmarkPoints} from './ExecutionGraphs';
it('Overview excludes benchmark, evaluation, fixed and simulated traces',()=>{
 const rows=[{id:'normal',status:'completed',duration_ms:25},{id:'benchmark',status:'completed',duration_ms:10},{id:'evaluation',evaluation_only:true,status:'completed',duration_ms:4},{id:'fixed',baseline:'fixed_medium',status:'completed',duration_ms:40},{id:'sandbox',simulated:true,status:'completed',duration_ms:1}];
 expect(overviewPoints(rows,[{rows:[{trace_id:'benchmark'}]}])).toEqual([{name:'1',adaptive:25,id:'normal'}]);
});
it('uses real elapsed timestamps instead of summing parallel node durations',()=>{
 const points=stagePoints({id:'one',events:[{request_id:'other',event:'analysis',elapsed_ms:2},{event:'analysis',elapsed_ms:3},{event:'node_finished',elapsed_ms:20,node:{operation:'calculate',status:'completed',duration_ms:12}},{event:'node_finished',elapsed_ms:21,node:{operation:'verify',status:'skipped',duration_ms:0}},{event:'node_finished',elapsed_ms:23,node:{operation:'synthesize',status:'completed',duration_ms:18}},{event:'escalation',elapsed_ms:24}]});
 expect(points.map(p=>p.elapsed)).toEqual([3,20,23,24]);expect(points[2].duration).toBe(18);expect(points[3].duration).toBeNull();
});
it('benchmark comparison retains failed, timed-out, incomplete and repeated attempts by case',()=>{
 const row=(arm:string,status:string,duration_ms:number,prompt='same')=>({case_id:'a',arm,status,duration_ms,prompt});
 const points=benchmarkPoints({rows:[row('adaptive','failed',42),row('fixed','stopped',1000),row('adaptive','completed',15),row('fixed','completed',9,'different')]});
 expect(points).toHaveLength(3);expect(points[0]).toMatchObject({adaptive:42,fixed:1000,adaptiveStatus:'failed',fixedStatus:'stopped'});expect(points[1]).toMatchObject({adaptive:15,fixed:null});
 expect(benchmarkPoints({rows:[{...row('adaptive','completed',1),simulated:true}]})).toEqual([]);
});
