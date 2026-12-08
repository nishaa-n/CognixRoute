import {useCallback,useEffect,useRef,useState} from 'react';
import {useQueryClient} from '@tanstack/react-query';
import {api} from './api';
type Data=Record<string,any>;
export function useLearningMonitoring(mode:string,providerMode:string,enabled:boolean) {
 const cache=useQueryClient();
 const [connection,setConnection]=useState<'Live Monitoring'|'Reconnecting'|'Disconnected'>('Reconnecting');
 const [transport,setTransport]=useState('');
 const [snapshot,setSnapshot]=useState<Data|null>(null);
 const current=useRef('');current.current=mode+':'+providerMode;
 const publish=useCallback((data:Data)=>{
  if(!data || !data.model || !data.routing || !data.steps)throw new Error('Invalid monitoring snapshot');
  if(data.mode+':'+data.provider_mode!==current.current)return;
  setSnapshot(data);setConnection('Live Monitoring');
  cache.setQueryData(['intent-model'],data.model);
  cache.setQueryData(['learn-status',data.mode,data.provider_mode],data.routing);
 },[cache]);
 const refresh=useCallback(async()=>{
  const data=await api('/learning/monitor?mode='+mode+'&provider_mode='+providerMode);
  publish(data);return data;
 },[mode,providerMode,publish]);
 useEffect(()=>{
  if(!enabled)return;
  let stopped=false,source:EventSource|null=null,poll:ReturnType<typeof setInterval>|undefined,retry:ReturnType<typeof setTimeout>|undefined;
  setSnapshot(null);setConnection('Reconnecting');
  const polling=async()=>{
   try{const data=await api('/learning/monitor?mode='+mode+'&provider_mode='+providerMode);if(!stopped){publish(data);setTransport('Polling');}}
   catch{if(!stopped)setConnection('Disconnected');}
  };
  const fallback=()=>{if(!poll){void polling();poll=setInterval(()=>void polling(),5000);}};
  const live=()=>{if(poll){clearInterval(poll);poll=undefined;}setConnection('Live Monitoring');setTransport('SSE');};
  const connect=()=>{
   if(stopped)return;
   if(typeof EventSource==='undefined'){fallback();return;}
   source=new EventSource('/api/learning/events?mode='+mode+'&provider_mode='+providerMode,{withCredentials:true});
   source.addEventListener('snapshot',event=>{
    if(stopped)return;
    try{const data=JSON.parse((event as MessageEvent).data);if(data.mode===mode && data.provider_mode===providerMode){publish(data);live();}}catch{source?.close();fallback();}
   });
   source.addEventListener('heartbeat',()=>{if(!stopped)live();});
   source.onerror=()=>{if(stopped)return;source?.close();setConnection('Reconnecting');fallback();retry=setTimeout(connect,15000);};
  };
  connect();
  return()=>{stopped=true;source?.close();if(poll)clearInterval(poll);if(retry)clearTimeout(retry);};
 },[enabled,mode,providerMode,publish]);
 return {connection,transport,snapshot:snapshot?.mode===mode&&snapshot?.provider_mode===providerMode?snapshot:null,refresh};
}
