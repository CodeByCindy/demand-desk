"""The forecasting method. Deliberately simple and explainable: no machine-learning library.

Forecast for a day = weighted average of the same hour on the same weekday in the last 4 weeks (newest weighted most;
holidays are matched with earlier Sundays/holidays). There is deliberately no trend adjustment: on real CAISO data a week-over-week
trend term made the forecast worse (holiday weeks distort it), so it was removed.
The band comes from this method's own recent errors, so it is honest about how wrong the method has been.
Temperature is NOT used yet: see README for why and what it would take.
"""
import statistics as st
from datetime import date, timedelta

WEIGHTS = (0.4, 0.3, 0.2, 0.1)

def _nth_weekday(year, month, weekday, n):
    d = date(year, month, 1)
    d += timedelta(days=(weekday - d.weekday()) % 7)
    return d + timedelta(weeks=n - 1)
def _last_weekday(year, month, weekday):
    d = date(year + (month == 12), month % 12 + 1, 1) - timedelta(days=1)
    return d - timedelta(days=(d.weekday() - weekday) % 7)
def _observed(d): return d - timedelta(days=1) if d.weekday() == 5 else d + timedelta(days=1) if d.weekday() == 6 else d

def holidays(year):
    """US federal holidays that visibly lower demand (weekend-like days)."""
    fixed = [date(year, 1, 1), date(year, 6, 19), date(year, 7, 4), date(year, 12, 25)]
    return {_observed(d) for d in fixed} | {_nth_weekday(year, 1, 0, 3), _nth_weekday(year, 2, 0, 3), _last_weekday(year, 5, 0),
                                              _nth_weekday(year, 9, 0, 1), _nth_weekday(year, 11, 3, 4)}

NAMES = ['monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday']
def day_kind(d):
    """'holiday' for the federal holidays above, otherwise the weekday name."""
    return 'holiday' if d in holidays(d.year) else NAMES[d.weekday()]

def reference_pool(target, past):
    """Past days that behave like `target`: the same weekday (holidays excluded), or for a holiday, earlier Sundays and holidays."""
    if day_kind(target) == 'holiday': return [d for d in past if day_kind(d) == 'holiday' or d.weekday() == 6]
    return [d for d in past if d.weekday() == target.weekday() and day_kind(d) != 'holiday']

def as_hours(points):
    """Hourly points -> {local_hour: MW}. On a daylight-saving day the repeated hour is averaged."""
    acc = {}
    for p in points: acc.setdefault(p['hour'], []).append(p['mw'])
    return {h: sum(v) / len(v) for h, v in acc.items()}

class NotEnoughHistory(ValueError): pass

def predict(history, target):
    """history: {date: {hour: MW}} of complete past days. Uses only days before `target`. Returns {hour: MW} plus explanation."""
    past = {d: v for d, v in history.items() if d < target}
    kind = day_kind(target)
    refs = sorted(reference_pool(target, past), reverse=True)[:len(WEIGHTS)]
    if len(refs) < 2: raise NotEnoughHistory(f'Need at least 2 earlier comparable days ({kind}); found {len(refs)}.')
    w = WEIGHTS[:len(refs)]; total = sum(w)
    profile = {}
    for h in range(24):
        vals = [(wi, past[d][h]) for wi, d in zip(w, refs) if h in past[d]]
        if vals: profile[h] = sum(a * b for a, b in vals) / sum(a for a, _ in vals)
    return profile, {'kind': kind, 'reference_days': [str(d) for d in refs], 'weights': [round(x / total, 2) for x in w]}

def quantile(sorted_vals, q):
    if not sorted_vals: raise ValueError('No values')
    pos = q * (len(sorted_vals) - 1); lo = int(pos); hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)

def rolling_backtest(history, days=21):
    """Re-run the method as if on each of the last `days` complete days (using only earlier data) and score it against what happened.
    Also scores the naive comparison 'same day last week'. Returns (per-day results, pooled signed hourly errors)."""
    results, errors = [], []
    for d in sorted(history, reverse=True):
        if len(results) >= days: break
        try: f, _ = predict(history, d)
        except NotEnoughHistory: continue
        actual = history[d]; hrs = [h for h in f if h in actual and actual[h] > 0]
        if len(hrs) < 20: continue
        signed = [(actual[h] - f[h]) / f[h] for h in hrs]; errors += signed
        ape = [abs(actual[h] - f[h]) / actual[h] * 100 for h in hrs]
        week = history.get(d - timedelta(days=7)); base = None
        if week: bh = [h for h in hrs if h in week]; base = st.mean(abs(actual[h] - week[h]) / actual[h] * 100 for h in bh) if len(bh) >= 20 else None
        pk_f = max(f, key=f.get); pk_a = max(actual, key=actual.get)
        results.append({'date': str(d), 'mape_pct': round(st.mean(ape), 3), 'baseline_mape_pct': None if base is None else round(base, 3),
                        'peak_error_pct': round((f[pk_f] - actual[pk_a]) / actual[pk_a] * 100, 3), 'peak_hour_diff': pk_f - pk_a})
    return sorted(results, key=lambda r: r['date']), errors

def band(errors, lo=0.10, hi=0.90):
    """Multipliers (low, high) so ~80% of recent hours would have landed inside forecast*[low, high]."""
    s = sorted(errors)
    return 1 + quantile(s, lo), 1 + quantile(s, hi)

def summarize(results):
    if not results: return None
    m = [r['mape_pct'] for r in results]; paired = [r for r in results if r['baseline_mape_pct'] is not None]
    out = {'days': len(results), 'mean_mape_pct': round(st.mean(m), 2), 'worst_mape_pct': round(max(m), 2),
           'mean_abs_peak_error_pct': round(st.mean(abs(r['peak_error_pct']) for r in results), 2),
           'peak_hour_within_1h_pct': round(100 * sum(abs(r['peak_hour_diff']) <= 1 for r in results) / len(results), 1),
           'baseline_mean_mape_pct': None, 'beats_baseline_days': None, 'paired_days': len(paired)}
    if paired:
        out['baseline_mean_mape_pct'] = round(st.mean(r['baseline_mape_pct'] for r in paired), 2)
        out['beats_baseline_days'] = sum(r['mape_pct'] < r['baseline_mape_pct'] for r in paired)
    return out
