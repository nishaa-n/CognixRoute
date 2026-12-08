import {useEffect,useSyncExternalStore} from 'react';
import {useQuery} from '@tanstack/react-query';
import {api} from './api';
import {currencySnapshot,subscribeCurrency,selectCurrency,setExchangeRate,budgetFromUsd,budgetToUsd} from './currencyStore';
export const useCurrency=()=>useSyncExternalStore(subscribeCurrency,currencySnapshot);
export function CurrencySelector() {
 const state=useCurrency();
 const rate=useQuery({queryKey:['exchange-rate'],queryFn:()=>api('/currency'),staleTime:6*3600000,refetchInterval:6*3600000,retry:1});
 useEffect(()=>{if(rate.data?.rate || rate.data?.status)setExchangeRate(rate.data);},[rate.data]);
 return <label className="currency-selector" title={state.fx.rate?`1 USD = ${state.fx.rate} INR · ${state.fx.date} · ${state.fx.status}`:'INR reference rate unavailable; USD accounting is preserved'}>
  <span className="sr-only">Display currency</span><select aria-label="Display currency" value={state.currency} onChange={e=>selectCurrency(e.target.value as 'INR'|'USD')}><option value="INR">INR (₹)</option><option value="USD">USD ($)</option></select>
 </label>;
}
export function BudgetInput({valueUsd,onChangeUsd,placeholder='No cap'}:{valueUsd:string|number|null|undefined;onChangeUsd:(value:string)=>void;placeholder?:string}) {
 const state=useCurrency();
 return <input aria-label={`Budget in ${state.currency}`} type="number" min="0" step="any" value={budgetFromUsd(valueUsd)} disabled={state.currency==='INR'&&!state.fx.rate} onChange={e=>onChangeUsd(budgetToUsd(e.target.value))} placeholder={state.currency==='INR'&&!state.fx.rate?'Rate unavailable':placeholder}/>;
}
