"""Cached reference FX for presentation/budget entry; provider accounting stays USD."""
import asyncio
import math
import time
from datetime import date
from decimal import Decimal
import httpx
from . import storage

URL = 'https://api.frankfurter.dev/v2/providers/ecb/rate/USD/INR'
_lock = asyncio.Lock()
REFRESH_SECONDS = 6 * 3600
RETRY_SECONDS = 300


def snapshot():
    saved = storage.config('usd_inr_reference', {}) or {}
    rate = saved.get('rate')
    stale = not rate or time.time() - saved.get('fetched_at', 0) > REFRESH_SECONDS
    if saved.get('date'):
        try: stale = stale or (date.today() - date.fromisoformat(saved['date'])).days > 4
        except ValueError: stale = True
    return {**saved, 'base': 'USD', 'quote': 'INR', 'rate': rate, 'stale': stale,
            'status': 'unavailable' if not rate else 'stale' if stale or saved.get('refresh_error') else 'available',
            'source': 'Frankfurter / European Central Bank reference rate', 'source_url': URL}


async def refresh():
    async with _lock:
        current = snapshot()
        if current['rate'] and not current['stale']:
            return current
        if time.time() - (storage.config('fx_last_attempt', 0) or 0) < RETRY_SECONDS:
            return current
        storage.set_config('fx_last_attempt', time.time())
        try:
            async with httpx.AsyncClient(timeout=8) as client:
                response = await client.get(URL)
                response.raise_for_status()
                data = response.json()
            rate = float(data['rate'])
            if not math.isfinite(rate) or rate <= 0 or data.get('base', '').upper() != 'USD' or data.get('quote', '').upper() != 'INR':
                raise ValueError('Unexpected exchange-rate response')
            rate_date = date.fromisoformat(data['date'])
            if rate_date > date.today(): raise ValueError('Future exchange-rate date')
            storage.set_config('usd_inr_reference', {'rate': rate, 'date': data['date'], 'fetched_at': time.time(), 'refresh_error': None})
        except (httpx.HTTPError, ValueError, TypeError, KeyError):
            if current.get('rate'):
                storage.set_config('usd_inr_reference', {**current, 'refresh_error': 'Rate refresh failed; last successful reference rate retained.'})
        return snapshot()


def to_usd(amount, selected, fx):
    if amount is None: return None
    amount = Decimal(str(amount))
    if not amount.is_finite() or amount < 0: raise ValueError('Budget must be a finite nonnegative amount')
    if selected == 'USD': return float(amount)
    if selected != 'INR': raise ValueError('Unsupported currency')
    if not amount:return 0.0
    if not fx.get('rate'): raise ValueError('INR exchange rate unavailable; enter a USD budget or retry later')
    return float(amount / Decimal(str(fx['rate'])))


def report(state, selected='INR', fx=None):
    """Add presentation values, preserving every original USD field and run FX snapshot."""
    import copy
    out = copy.deepcopy(state)
    effective_fx = fx or out.get('exchange_rate') or snapshot()
    rate = effective_fx.get('rate')
    out['conversion_rate_basis'] = 'run snapshot' if state.get('exchange_rate') else 'current reference for legacy record'
    out['exchange_rate'] = effective_fx
    out['display_currency'] = selected
    out['display_exchange_rate'] = effective_fx
    def convert(value):
        if value == 0:return 0.0
        return None if value is None or (selected == 'INR' and not rate) else value * rate if selected == 'INR' else value
    for row in out.get('rows', []): row['display_cost'] = convert(row.get('cost'))
    for arm in ('adaptive', 'fixed'):
        summary = out.get('summary', {}).get(arm)
        if summary is not None: summary['display_estimated_cost'] = convert(summary.get('estimated_cost_usd'))
    return out
