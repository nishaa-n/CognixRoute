// @vitest-environment jsdom
import {render,screen,cleanup} from '@testing-library/react';
import {afterEach,describe,expect,it} from 'vitest';
import {RouteIntelligence,graphHistory} from './RouteIntelligence';
afterEach(cleanup);
const plan={id:'local-deterministic',score:.57,rationale:'raw utility weights',nodes:[{id:'calc',component:'calculator',kind:'tool',status:'completed',dependencies:[]}]};
const run={id:'one',status:'completed',duration_ms:237,tokens:0,model_calls:0,tool_calls:1,escalations:0,cost:0,cost_status:'zero external API charge',analysis:{intent:'binomial_probability',complexity:'simple',risk:'normal',capabilities:['math']},confidence:{score:.99,calibrated:false},verification:{status:'deterministically_verified'}};
describe('route intelligence',()=>{
 it('shows real execution metrics and hides advanced telemetry by default',()=>{
  const {container}=render(<RouteIntelligence run={run} plan={plan} alternatives={[]} running={false} onExecute={()=>{}}/>);
  expect(screen.getByText('Binomial Probability')).toBeTruthy();
  expect(screen.getByText('Mathematical Computation')).toBeTruthy();
  expect(screen.getByText('237 ms')).toBeTruthy();
  expect(screen.getByText('Deterministically verified')).toBeTruthy();
  expect(screen.getByText('Calibration unavailable; no numerical correctness probability is claimed.')).toBeTruthy();
  expect(container.querySelector('details')?.open).toBe(false);
  expect(screen.getByText('Advanced Technical Details')).toBeTruthy();
 });
 it('never calls an unverified answer verified',()=>{
  render(<RouteIntelligence run={{...run,verification:{status:'heuristic'}}} plan={plan} alternatives={[]} running={false} onExecute={()=>{}}/>);
  expect(screen.getByText('Not independently verified')).toBeTruthy();
  expect(screen.queryByText('Deterministically verified')).toBeNull();
 });
 it('retains only real graph nodes and observed escalation transitions',()=>{
  const previous={id:'first',nodes:[{id:'a',component:'light',status:'failed',dependencies:[]}]};
  const next={id:'second',nodes:[{id:'b',component:'medium',status:'completed',dependencies:[]},{id:'c',component:'composer',status:'completed',dependencies:['b']}]};
  const history=graphHistory(next,{id:'r',plans:[previous,next],escalation_log:[{attempt:1,revised_route:'second'}]});
  expect(history?.nodes).toHaveLength(3);
  expect(history?.nodes[0].status).toBe('failed');
  expect(history?.nodes[2].dependencies).toEqual(['1:b']);
  expect(history?.escalationEdges).toEqual([{source:'0:a',target:'1:b',label:'Escalation 1'}]);
  expect(graphHistory(next,{id:'r',plans:[previous,next],escalation_log:[]})?.escalationEdges).toEqual([]);
 });
});

it('separates the target from precise eligible estimates and explains a fitted plateau',()=>{
 const {rerender}=render(<RouteIntelligence run={{...run,verification:{status:'heuristic'},confidence:{score:.94631,calibrated:true,verified:false,threshold:.7,calibration:{plateau:false}}}} plan={plan} alternatives={[]} running={false} onExecute={()=>{}}/>);
 expect(screen.getByText('94.63%')).toBeTruthy();expect(screen.queryByText('Confidence target')).toBeNull();
 rerender(<RouteIntelligence run={{...run,verification:{status:'heuristic'},confidence:{score:.94631,calibrated:true,verified:false,threshold:.99}}} plan={plan} alternatives={[]} running={false} onExecute={()=>{}}/>);
 expect(screen.getByText('94.63%')).toBeTruthy();expect(screen.queryByText('Confidence target')).toBeNull();
 rerender(<RouteIntelligence run={{...run,verification:{status:'heuristic'},confidence:{score:.95,calibrated:true,verified:false,threshold:.99,calibration:{plateau:true}}}} plan={plan} alternatives={[]} running={false} onExecute={()=>{}}/>);
 expect(screen.getByText('95.00%')).toBeTruthy();expect(screen.getByText(/Fitted probability plateau/)).toBeTruthy();
});
it('does not display an uncalibrated raw score as a correctness percentage',()=>{
 render(<RouteIntelligence run={{...run,verification:{status:'model_verified'},confidence:{score:.95,calibrated:false,verified:false,threshold:.7}}} plan={plan} alternatives={[]} running={false} onExecute={()=>{}}/>);
 expect(screen.queryByText('95%')).toBeNull();expect(screen.getByText('Estimated confidence').parentElement?.textContent).toContain('Unavailable');expect(screen.getByText('Not independently verified')).toBeTruthy();
});

it('uses calibrated answer probability and explains unavailable domain coverage',()=>{
 const {rerender}=render(<RouteIntelligence run={{...run,confidence:{score:null,calibrated_probability:.73123,calibrated:true,verified:false},verification:{status:'heuristic'}}} plan={plan} alternatives={[]} running={false} onExecute={()=>{}}/>);
 expect(screen.getByText('73.12%')).toBeTruthy();
 rerender(<RouteIntelligence run={{...run,confidence:{score:null,calibrated:false,calibration:{reason:'Complexity outside validated range'}},verification:{status:'heuristic'}}} plan={plan} alternatives={[]} running={false} onExecute={()=>{}}/>);
 expect(screen.getByText(/Complexity outside validated range/,{selector:'small'})).toBeTruthy();
 rerender(<RouteIntelligence run={{...run,confidence:{kind:'deterministic proof',verified:true,calibrated:false,score:1},verification:{status:'deterministically_verified'}}} plan={plan} alternatives={[]} running={false} onExecute={()=>{}}/>);
 expect(screen.getByText('Not applicable (exact verification)')).toBeTruthy();expect(screen.queryByText('100.00%')).toBeNull();
});
