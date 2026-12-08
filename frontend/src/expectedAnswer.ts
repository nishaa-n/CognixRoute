type Data=Record<string,any>;
export function expectedAnswer(value:any,row:Data):string{
 if(value==null)return 'Unavailable';
 if(typeof value!=='object')return String(value);
 if(Array.isArray(value))return value.map(v=>expectedAnswer(v,row)).join('; ');
 if(value.value!=null){
  const amount=value.value;
  const inr=value.currency==='INR'||((row.category==='financial'||/interest|reimbursement|cost|price|salary|profit|revenue/i.test(row.prompt||''))&&/₹|\bINR\b/.test(row.prompt||''));
  if(typeof amount==='number'&&inr)return new Intl.NumberFormat('en-IN',{style:'currency',currency:'INR',minimumFractionDigits:2,maximumFractionDigits:8}).format(amount);
  return (typeof amount==='number'?new Intl.NumberFormat('en-US',{maximumFractionDigits:15}).format(amount):String(amount))+(value.unit?' '+value.unit:'');
 }
 if(value.type==='absent')return 'The reference does not contain this information.';
 if(value.accept)return 'Accepted answers: '+expectedAnswer(value.accept,row);
 if(value.groups)return 'Required concepts: '+value.groups.map((g:any)=>expectedAnswer(g,row)).join(' · ');
 return Object.entries(value).filter(([k])=>!['type','tolerance','rel_tolerance'].includes(k)).map(([k,v])=>k.replaceAll('_',' ')+': '+expectedAnswer(v,row)).join('; ')||'See evaluation criteria';
}
