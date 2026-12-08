// @vitest-environment jsdom
import {renderHook,waitFor,cleanup,render,screen} from '@testing-library/react';
import {QueryClient,QueryClientProvider} from '@tanstack/react-query';
import {afterEach,expect,it,vi} from 'vitest';
import {useLearningMonitoring} from './useLearningMonitoring';
import {LearningControls} from './LearningControls';
vi.mock('./api',()=>({api:vi.fn()}));
import {api} from './api';
afterEach(()=>{cleanup();vi.unstubAllGlobals();vi.clearAllMocks();});
const snapshot={mode:'sandbox',provider_mode:'LOCAL_ONLY',model:{heldout:{accuracy:.91}},routing:{candidate:null},steps:{}};
it('polls actual snapshots without starting provider operations and detects disconnect',async()=>{
 vi.stubGlobal('EventSource',undefined);vi.mocked(api).mockResolvedValue(snapshot);
 const client=new QueryClient();const wrapper=({children}:any)=><QueryClientProvider client={client}>{children}</QueryClientProvider>;
 const {result}=renderHook(()=>useLearningMonitoring('sandbox','LOCAL_ONLY',true),{wrapper});
 await waitFor(()=>expect(result.current.connection).toBe('Live Monitoring'));
 expect(client.getQueryData(['intent-model'])).toEqual(snapshot.model);
 expect(vi.mocked(api).mock.calls.every(call=>String(call[0]).startsWith('/learning/monitor?'))).toBe(true);
});
it('accepts SSE updates and closes the connection when profile changes',async()=>{
 const sources:any[]=[];
 class Source{listeners:any={};close=vi.fn();onerror:any;constructor(){sources.push(this);}addEventListener(name:string,fn:any){this.listeners[name]=fn;}}
 vi.stubGlobal('EventSource',Source);
 const client=new QueryClient();const wrapper=({children}:any)=><QueryClientProvider client={client}>{children}</QueryClientProvider>;
 const {result,rerender}=renderHook(({profile})=>useLearningMonitoring('sandbox',profile,true),{wrapper,initialProps:{profile:'LOCAL_ONLY'}});
 sources[0].listeners.snapshot({data:JSON.stringify(snapshot)});
 await waitFor(()=>expect(result.current.snapshot?.model.heldout.accuracy).toBe(.91));
 sources[0].listeners.snapshot({data:JSON.stringify({...snapshot,model:{heldout:{accuracy:.96}}})});
 await waitFor(()=>expect(result.current.snapshot?.model.heldout.accuracy).toBe(.96));
 rerender({profile:'HYBRID_FREE'});expect(sources[0].close).toHaveBeenCalled();
 expect(result.current.snapshot).toBeNull();
});
it('shows only measurable progress and preserves blocked reasons',()=>{
 render(<LearningControls mode="sandbox" providerMode="LOCAL_ONLY" refresh={async()=>{}} steps={{collect:{status:'Running',done:2,total:4,progress_percent:50},fit:{status:'Blocked',reason:'Need independent outcomes'}}}/>);
 expect(screen.getAllByRole('progressbar')).toHaveLength(1);
 expect(screen.getByText('2 / 4 · 50%')).toBeTruthy();
 expect(screen.getByText('Need independent outcomes')).toBeTruthy();
});
it('reports a failed fallback connection without inventing live metrics',async()=>{
 vi.stubGlobal('EventSource',undefined);vi.mocked(api).mockRejectedValue(new Error('Backend unavailable'));
 const client=new QueryClient();const wrapper=({children}:any)=><QueryClientProvider client={client}>{children}</QueryClientProvider>;
 const {result}=renderHook(()=>useLearningMonitoring('sandbox','LOCAL_ONLY',true),{wrapper});
 await waitFor(()=>expect(result.current.connection).toBe('Disconnected'));
 expect(result.current.snapshot).toBeNull();expect(client.getQueryData(['intent-model'])).toBeUndefined();
});
