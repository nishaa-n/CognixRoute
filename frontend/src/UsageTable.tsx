type Usage = Record<string, number>;
const toolNames: Record<string,string> = {
 calculator:'Calculator',retriever:'Document Retriever',conversion:'Unit Conversion',
 csv:'CSV Analysis',metadata:'Metadata Extraction',
};
function readableName(id:string,kind:'model'|'tool') {
 if(kind==='tool'&&toolNames[id])return toolNames[id];
 return id.split('/').pop()!.replace(/[-_]/g,' ').replace(/\b[a-z]/g,c=>c.toUpperCase());
}
export function UsageTable({kind,usage}:{kind:'model'|'tool';usage?:Usage}) {
 const retired=new Set(['object_detector','object_detection','vision','image_ocr','image','ocr','live_camera']);
 const rows=Object.entries(usage||{}).filter(([id,count])=>!(kind==='tool'&&retired.has(id))&&Number.isFinite(count)&&count>0).sort((a,b)=>b[1]-a[1]||a[0].localeCompare(b[0]));
 const total=rows.reduce((sum,[,count])=>sum+count,0);
 const title=kind==='model'?'Model Usage':'Tool Usage';
 return <section className="panel usage-card" aria-label={title}>
  <div className="panel-heading"><h2>{title}</h2></div>
  {rows.length?<><div className="usage-table"><table><thead><tr><th>{kind==='model'?'Model name':'Tool name'}</th><th>Executions</th><th>Usage %</th><th><span className="sr-only">Usage indicator</span></th></tr></thead>
   <tbody>{rows.map(([id,count])=>{const percent=count/total*100,name=readableName(id,kind);return <tr key={id}><td title={id}>{name}</td><td>{count.toLocaleString()}</td><td>{percent.toLocaleString(undefined,{maximumFractionDigits:1})}%</td><td><progress aria-label={`${name} usage`} value={count} max={total}/></td></tr>;})}</tbody></table></div>
   <p className="usage-note">Each recorded request counts once per {kind} used. Percentages compare usage within this table. Removed tools are excluded; original history is retained.</p></>:<p className="usage-note">No recorded {kind} executions in this mode yet.</p>}
 </section>;
}
