export type FX = {rate?:number|null;date?:string;fetched_at?:number;status?:string;source?:string;stale?:boolean;source_url?:string};
type State={currency:'INR'|'USD';fx:FX};
let state:State={currency:typeof localStorage!=='undefined' && localStorage.getItem('nr-currency')==='USD'?'USD':'INR',fx:{status:'unavailable'}};
const listeners=new Set<()=>void>();
export const currencySnapshot=()=>state;
export const subscribeCurrency=(fn:()=>void)=>{listeners.add(fn);return()=>{listeners.delete(fn);};};
export function selectCurrency(currency:'INR'|'USD') {state={...state,currency};localStorage.setItem('nr-currency',currency);listeners.forEach(fn=>fn());}
export function setExchangeRate(fx:FX) {state={...state,fx};listeners.forEach(fn=>fn());}
export function formatCost(usd:number|null|undefined,_status?:string,fx?:FX) {
 if(usd==null || !Number.isFinite(usd))return 'Unavailable';
 const currency=state.currency;
 if(usd===0)return currency==='INR'?'₹0.00':'$0.00';
 const rate=(fx || state.fx).rate;
 if(currency==='INR' && !(rate && rate>0))return 'Unavailable';
 const amount=currency==='INR'?usd*rate!:usd;
 const abs=Math.abs(amount);
 const symbol=currency==='INR'?'₹':'$';
 if(abs<.000001)return symbol+amount.toExponential(4);
 const digits=abs<.01?8:abs<1?6:2;
 return symbol+amount.toLocaleString(currency==='INR'?'en-IN':'en-US',{minimumFractionDigits:digits,maximumFractionDigits:digits});
}
export function budgetFromUsd(usd:string|number|null|undefined) {
 if(usd==='' || usd==null)return '';
 if(state.currency==='INR' && !state.fx.rate)return '';
 return String(Number((Number(usd)*(state.currency==='INR'?state.fx.rate!:1)).toPrecision(14)));
}
export function budgetToUsd(amount:string) {return amount===''?'':String(Number(amount)/(state.currency==='INR'?state.fx.rate!:1));}
export function withCurrencyReport(data:any,fx?:FX):any {
 const current=fx || state.fx;
 const add=(value:any):any=>{
  if(Array.isArray(value))return value.map(add);
  if(value && typeof value==='object') {
   const out={...value};
   for(const [key,usd] of Object.entries(value)) {
    if(['cost','expected_cost','estimated_cost_usd','known_cost_usd','max_cost'].includes(key) && (usd==null || typeof usd==='number'))
      out[key+'_display']={usd,inr:typeof usd==='number' && current.rate?usd*current.rate:null,formatted:formatCost(usd as number|null,undefined,current)};
   }
   for(const [key,child] of Object.entries(value)) if(child && typeof child==='object')out[key]=add(child);
   return out;
  }
  return value;
 };
 return {display_currency:state.currency,exchange_rate:current,data:add(data)};
}
