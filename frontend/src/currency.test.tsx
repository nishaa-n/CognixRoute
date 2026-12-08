// @vitest-environment jsdom
import {render,screen,cleanup} from '@testing-library/react';
import {act} from '@testing-library/react';
import {afterEach,beforeEach,expect,it} from 'vitest';
import {selectCurrency,setExchangeRate,formatCost,budgetFromUsd,budgetToUsd,withCurrencyReport,currencySnapshot} from './currencyStore';
import {useCurrency} from './CurrencyControls';
afterEach(cleanup);
beforeEach(()=>{selectCurrency('INR');setExchangeRate({rate:90.25,status:'available',date:'2026-01-01'});});
it('converts costs without changing USD data and never rounds tiny nonzero costs to zero',()=>{
 expect(formatCost(.01)).toContain('₹0.902500');
 expect(formatCost(0)).toBe('₹0.00');
 expect(formatCost(1e-12)).not.toBe('₹0.00');
 selectCurrency('USD');expect(formatCost(0)).toBe('$0.00');expect(formatCost(.01)).toContain('$0.010000');
 setExchangeRate({status:'unavailable'});selectCurrency('INR');expect(formatCost(.01)).toBe('Unavailable');expect(formatCost(0)).toBe('₹0.00');
});
it('preserves the allocated USD budget across display currency changes',()=>{
 expect(budgetFromUsd(2)).toBe('180.5');expect(budgetToUsd('180.5')).toBe('2');
 selectCurrency('USD');expect(budgetFromUsd(2)).toBe('2');expect(localStorage.getItem('nr-currency')).toBe('USD');
});
it('rerenders historical values immediately and exports both currencies with rate metadata',()=>{
 function History(){useCurrency();return <span>{formatCost(.02)}</span>;}
 render(<History/>);expect(screen.getByText('₹1.81')).toBeTruthy();
 act(()=>selectCurrency('USD'));expect(screen.getByText('$0.020000')).toBeTruthy();
 const original={rows:[{cost:.02}],summary:{adaptive:{estimated_cost_usd:.02}}};
 const exported=withCurrencyReport(original,{rate:80,date:'2026-01-01'});
 expect(exported.data.rows[0].cost_display.inr).toBe(1.6);
 expect(exported.data.rows[0].cost).toBe(.02);
 expect(exported.exchange_rate.rate).toBe(80);
 expect(original.rows[0]).toEqual({cost:.02});
 expect(currencySnapshot().currency).toBe('USD');
});
