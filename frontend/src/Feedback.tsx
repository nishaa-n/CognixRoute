import {useState} from 'react';
import {api} from './api';
export function Feedback({id}:{id:string}){
 const [answer,setAnswer]=useState(''),[message,setMessage]=useState('');
 async function send(helpful:boolean){try{const r=await api('/runs/'+id+'/feedback',{helpful,corrected_answer:answer});setMessage(r.reason);}catch(e){setMessage((e as Error).message);}}
 return <details className="response-feedback"><summary>Response feedback</summary><p>Feedback is recorded. Only independently validated corrections can become training evidence.</p><label>Corrected answer (optional)<textarea value={answer} onChange={e=>setAnswer(e.target.value)} rows={2}/></label><div className="button-row"><button onClick={()=>send(true)}>Helpful</button><button onClick={()=>send(false)}>Needs correction</button></div>{message&&<p role="status">{message}</p>}</details>;
}
