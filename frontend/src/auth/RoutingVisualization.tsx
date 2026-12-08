import { useEffect, useRef, useState } from 'react';
import { Pause, Play } from 'lucide-react';
type SceneHandle={setPaused:(paused:boolean)=>void;dispose:()=>void};
export function RoutingVisualization(){
 const host=useRef<HTMLDivElement>(null),scene=useRef<SceneHandle|null>(null),pausedRef=useRef(false);
 const [fallback,setFallback]=useState(false),[ready,setReady]=useState(false),[manualPause,setManualPause]=useState(false);
 const [reduced,setReduced]=useState(false),[hidden,setHidden]=useState(document.hidden),[offscreen,setOffscreen]=useState(false);
 const paused=manualPause||reduced||hidden||offscreen;pausedRef.current=paused;
 useEffect(()=>{
  const media=window.matchMedia?.('(prefers-reduced-motion: reduce)');
  const update=()=>setReduced(Boolean(media?.matches));update();media?.addEventListener('change',update);
  const visibility=()=>setHidden(document.hidden);document.addEventListener('visibilitychange',visibility);
  const observer=typeof IntersectionObserver!=='undefined'?new IntersectionObserver(([entry])=>setOffscreen(!entry.isIntersecting),{threshold:.05}):null;
  if(host.current)observer?.observe(host.current);
  return()=>{media?.removeEventListener('change',update);document.removeEventListener('visibilitychange',visibility);observer?.disconnect();};
 },[]);
 useEffect(()=>{
  let disposed=false;
  if(typeof window.WebGL2RenderingContext==='undefined'){setFallback(true);return;}
  import('./scene/scene.runtime.js').then(({mountScene})=>{
   if(disposed||!host.current)return;
   scene.current=mountScene(host.current,{paused:pausedRef.current,onFailure:()=>{if(!disposed)setFallback(true);}});setReady(true);
  }).catch(()=>{if(!disposed)setFallback(true);});
  return()=>{disposed=true;const current=scene.current;scene.current=null;queueMicrotask(()=>current?.dispose());};
 },[]);
 useEffect(()=>{if(fallback){const current=scene.current;scene.current=null;queueMicrotask(()=>current?.dispose());}else scene.current?.setPaused(paused);},[paused,fallback]);
 return <figure className="cr-routing-visual" aria-label="Conceptual adaptive AI routing architecture">
  <div ref={host} className="cr-scene-host" hidden={fallback}/>
  {fallback&&<div className="cr-scene-fallback" aria-label="Static architecture fallback"><svg viewBox="0 0 520 330" role="img" aria-label="Models, tools and retriever connected to CognixRoute">
   <g fill="none" stroke="#326b99" strokeWidth="2"><path d="M100 80Q260 60 260 165T420 250M420 80Q260 60 260 165T100 250M100 165H420"/></g>
   {[['Light LLM',100,80],['Advanced LLM',420,80],['Tools',100,165],['Retriever',420,165],['Medium LLM',100,250],['Verifier LLM',420,250],['CognixRoute',260,165]].map(([label,x,y])=><g key={label}><rect x={Number(x)-66} y={Number(y)-24} width="132" height="48" rx="12" fill="#101f36" stroke="#51d9f8"/><text x={x} y={Number(y)+5} fill="#d9efff" fontSize="13" textAnchor="middle">{label}</text></g>)}
  </svg></div>}
  <figcaption><span><i/>{fallback?'Static architecture · WebGL unavailable':reduced?'Architecture · reduced motion':ready?'Conceptual architecture · no live data':'Loading 3D architecture…'}</span>
   {!fallback&&<button type="button" onClick={()=>setManualPause(v=>!v)} disabled={reduced} aria-pressed={manualPause} aria-label={manualPause?'Resume animation':'Pause animation'}>{manualPause?<Play size={13}/>:<Pause size={13}/>}</button>}
  </figcaption>
 </figure>;
}
