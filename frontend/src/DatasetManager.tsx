import {useEffect,useRef,useState} from 'react';
import {useQuery,useQueryClient} from '@tanstack/react-query';
import {api,download} from './api';
type Data=Record<string,any>;
const blank=()=>({question:'',expected_answer:''});
export function DatasetManager({onSelect,onDirty,datasets=[],selected}:{onSelect:(id:string)=>void;onDirty:(dirty:boolean)=>void;datasets?:Data[];selected?:string}) {
 const query=useQueryClient(),library=useQuery({queryKey:['custom-datasets'],queryFn:()=>api('/custom-datasets')}),docs=useQuery({queryKey:['documents'],queryFn:()=>api('/documents')});
 const [view,setView]=useState(''),[name,setName]=useState('My benchmark'),[id,setId]=useState('');
 const [rows,setRows]=useState<Data[]>([]),[references,setReferences]=useState<string[]>([]),[validation,setValidation]=useState<Data|null>(null);
 const [message,setMessage]=useState(''),[busy,setBusy]=useState(false),[source,setSource]=useState<Data>({}),[dirty,setDirty]=useState(false);
 useEffect(()=>onDirty(dirty),[dirty,onDirty]);
 const input=useRef<HTMLInputElement>(null);
 async function action(fn:()=>Promise<void>){setBusy(true);setMessage('');try{await fn();}catch(e){setMessage((e as Error).message);}finally{setBusy(false);}}
 async function upload(file?:File){if(!file)return;await action(async()=>{
  const data=new FormData();data.append('file',file);
  if(/\.(pdf|txt)$/i.test(file.name)){const doc=await api('/custom-datasets/references',data);setReferences(v=>[...new Set([...v,doc.id])].slice(0,8));setDirty(true);await docs.refetch();setMessage(`${doc.name} saved as reference material. Add questions and independently approved expected answers.`);return;}
  const parsed=await api('/custom-datasets/parse',data);setId('');setName(file.name.replace(/\.[^.]+$/,''));setRows(parsed.cases);setValidation(parsed);setSource({filename:file.name,file_size:file.size,file_type:file.name.split('.').pop()?.toUpperCase()});setDirty(true);setView('manual');
 });}
 async function save(){await action(async()=>{
  const body={name,cases:rows,reference_ids:references,source};const checked=await api('/custom-datasets/validate',body);setValidation(checked);
  const saved=await api('/custom-datasets'+(id?'/'+id:''),body,id?'PUT':'POST');setId(saved.id);setRows(saved.cases);setDirty(false);
  await query.invalidateQueries({queryKey:['custom-datasets']});await query.invalidateQueries({queryKey:['benchmark-datasets']});
  if(checked.runnable){onSelect(saved.id);setMessage('Benchmark saved and selected.');}else setMessage('Draft saved. Correct the entries listed below.');
 });}
 function load(d:Data){setId(d.id);setName(d.name);setRows(d.cases);setReferences(d.reference_ids||[]);setSource(d.source||{});setValidation(d.validation);setDirty(false);}
 function choose(value:string){if(value.startsWith('__')){setView(value.slice(2));if(value==='__manual'){setId('');setName('My benchmark');setRows([blank()]);setReferences([]);setValidation(null);setSource({});setDirty(true);}return;}setView('');setDirty(false);onSelect(value);}
 function edit(index:number,key:string,value:string){setDirty(true);setRows(v=>v.map((r,i)=>i===index?{...r,[key]:value}:r));setValidation(null);}
 return <section className="panel dataset-manager"><h2>Benchmark dataset</h2>
 <label>Dataset source<select aria-label="Dataset source" value={view?'__'+view:selected||''} onChange={e=>choose(e.target.value)}>
 <optgroup label="Demo Datasets">{datasets.filter(d=>!d.id.startsWith('custom-')).map(d=><option key={d.id} value={d.id}>{d.name}</option>)}</optgroup>
 <option value="__upload">Upload Custom Dataset</option><option value="__library">Previously Uploaded Datasets</option><option value="__references">Knowledge Base Files</option><option value="__manual">Create Custom Benchmark</option>
 <optgroup label="Previously Uploaded Datasets">{(library.data||[]).map((d:Data)=><option key={d.id} value={d.id}>{d.name} · {d.cases.length} cases</option>)}</optgroup></select></label>
 {Boolean(datasets.find(d=>d.id===selected)?.excluded_cases?.length)&&<p role="status">{datasets.find(d=>d.id===selected)?.excluded_cases.length} removed image cases excluded from active execution. Audio cases remain supported.</p>}
 <button className="full" onClick={()=>setView('upload')}>Upload Dataset</button>
 {view==='upload'&&<div className="upload-dialog" role="dialog" aria-label="Upload custom dataset"><div className="dataset-drop" onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();upload(e.dataTransfer.files[0]);}}><p>Drop CSV, JSON, JSONL or XLSX. PDF and TXT are reference material. Maximum 12 MB, 500 cases.</p><button disabled={busy} onClick={()=>input.current?.click()}>Choose file</button><input ref={input} hidden type="file" accept=".csv,.json,.jsonl,.xlsx,.pdf,.txt" aria-label="Upload benchmark dataset" onChange={e=>{upload(e.target.files?.[0]);e.target.value='';}}/></div><div className="button-row"><button onClick={()=>action(async()=>download('benchmark-template.csv',await api('/custom-datasets/template/csv'),true))}>CSV template</button><button onClick={()=>action(async()=>download('benchmark-template.json',await api('/custom-datasets/template/json')))}>JSON template</button><button onClick={()=>setView('')}>Close</button></div></div>}
 {view==='library'&&<div className="dataset-library">{(library.data||[]).map((d:Data)=><article className="dataset-library-row" key={d.id}><strong>{d.name}</strong><small>{d.source?.filename||'Created benchmark'} · {d.source?.file_type||d.source?.filename?.split('.').pop()?.toUpperCase()||'JSON'} · {d.cases.length} cases · {d.validation.runnable?'Valid':'Needs corrections'}</small><div className="button-row"><button disabled={!d.validation.runnable} onClick={()=>{load(d);onSelect(d.id);setView('');}}>Use</button><button onClick={()=>{load(d);setView('manual');}}>Edit / Rename</button><button onClick={()=>download(d.name+'.json',d.cases)}>Download</button><button onClick={()=>action(async()=>{if(!window.confirm(`Delete “${d.name}”? Completed results are preserved.`))return;await api('/custom-datasets/'+d.id,undefined,'DELETE');await library.refetch();await query.invalidateQueries({queryKey:['benchmark-datasets']});})}>Delete</button></div></article>)}{!library.data?.length&&<p>No uploaded datasets yet.</p>}</div>}
 {view==='references'&&<><p>Reference documents accompany both pipelines. Expected answers never enter the knowledge index.</p>{(docs.data||[]).map((d:Data)=><label className="checkbox" key={d.id}><input type="checkbox" checked={references.includes(d.id)} disabled={references.length>=8&&!references.includes(d.id)} onChange={e=>{setReferences(v=>e.target.checked?[...v,d.id]:v.filter(x=>x!==d.id));setDirty(true);}}/>{d.name}</label>)}<button onClick={()=>{if(!rows.length)setRows([blank()]);setView('manual');}}>Create benchmark with selected files</button></>}
 {view==='manual'&&<><label>Dataset name<input value={name} maxLength={160} onChange={e=>{setName(e.target.value);setDirty(true);}}/></label>{source.filename&&<p>{source.filename} · {source.file_type||source.filename.split('.').pop()?.toUpperCase()} · {Number(source.file_size||0).toLocaleString()} bytes · {rows.length} cases · {validation?`${validation.valid} valid, ${validation.invalid} invalid`:'Awaiting validation'}</p>}
 <div className="dataset-preview" aria-label="Editable dataset preview">{rows.map((r,index)=><div className="case-editor" key={r.id||index}><label>Question<textarea rows={2} value={r.question??r.prompt??''} onChange={e=>edit(index,'question',e.target.value)}/></label><label>Expected answer<textarea rows={2} value={typeof r.expected_answer==='object'?JSON.stringify(r.expected_answer):String(r.expected_answer??'')} onChange={e=>edit(index,'expected_answer',e.target.value)}/></label><button onClick={()=>{setRows(v=>v.filter((_,i)=>i!==index));setDirty(true);setValidation(null);}}>Remove test case</button></div>)}</div>
 <div className="button-row"><button disabled={rows.length>=500} onClick={()=>{setRows(v=>[...v,blank()]);setDirty(true);setValidation(null);}}>Add test case</button><button disabled={busy||!rows.length||!name.trim()} onClick={save}>Save benchmark</button></div>{validation?.errors?.length>0&&<ul className="validation-errors">{validation?.errors?.map((e:Data,i:number)=><li key={i}>Case {e.row}: {e.message}</li>)}</ul>}</>}
 {busy&&<p role="status">Processing…</p>}{message&&<p role="status">{message}</p>}
 </section>;
}
