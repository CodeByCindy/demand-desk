"""The forecast agent as a LangGraph graph: plan -> get past demand -> forecast -> self-check -> compare -> summary (-> optional AI explanation).
Two conditional edges decide the path: stop if there is too little history, and call the language model only if one is configured.
The forecast itself is plain statistics (model.py); the language model never produces numbers. Every step is recorded for the dashboard."""
import statistics as st
from datetime import timedelta
from .data import REGIONS, REGION, TZ, today
from . import model, providers
from .providers import DataUnavailable
from .llm_writer import LLMWriter
from typing import Any, TypedDict
from langgraph.graph import StateGraph, START, END

HISTORY_DAYS = 56          # eight weeks of actual demand
BACKTEST_DAYS = 21
PAST_DAYS = 28            # past days that can be replayed against what really happened

class InputError(ValueError): pass

def fmt_hour(h): return f'{h % 12 or 12} {"AM" if h < 12 else "PM"}'
def mw(v): return f'{round(v):,} MW'


class FState(TypedDict, total=False):
    region: str; target: Any; t0: Any; steps: list; path: list; sources: list; skipped: list; history: dict; enough: bool; forecast: dict; why: dict
    results: list; errors: list; lo: float; hi: float; acc: dict; base: Any; published: Any; pub_note: Any; cmp: Any; energy: Any; hours: list; peak_h: int
    curve: list; facts: dict; text: str; explanation: str; result: dict

def _cfg(config): return (config or {}).get('configurable', {})

def n_plan(s, config):
    t0 = today(); region = s['region']
    if region not in REGIONS: raise InputError('Choose a supported area')
    target = s.get('target') or t0 + timedelta(days=1)
    if not t0 - timedelta(days=PAST_DAYS) <= target <= t0 + timedelta(days=30): raise InputError(f'Choose a date from {PAST_DAYS} days ago to 30 days ahead')
    providers.set_deadline(420)
    steps = [{'title': '1. Plan', 'detail': f'Forecast {REGIONS[region]} for {target:%A %b %d, %Y}. Method: average the same hour on the same weekday over the last 4 weeks (newest weighted most). Needs about {HISTORY_DAYS} days of actual demand.'}]
    return {'t0': t0, 'target': target, 'steps': steps, 'path': ['plan']}

def n_history(s, config):
    t0 = s['t0']; first, last = t0 - timedelta(days=HISTORY_DAYS), t0 - timedelta(days=1)
    days, sources, skipped = providers.load_actuals(first, last, s['region'])
    history = {d: model.as_hours(p) for d, p in days.items()}; steps = s['steps']
    if len(history) >= 28:
        steps.append({'title': '2. Get past demand (tool: CAISO OASIS)', 'detail': f'{len(history)} complete days of actual hourly demand, {min(history)} to {max(history)}.' + (f' Skipped incomplete days: {", ".join(skipped)}.' if skipped else '')})
    return {'history': history, 'sources': sources, 'skipped': skipped, 'enough': len(history) >= 28, 'steps': steps, 'path': s['path'] + ['get_history']}

def after_history(s): return 'forecast' if s['enough'] else 'abort'

def n_abort(s, config): raise DataUnavailable(f'Only {len(s["history"])} complete days of actual demand are available; need at least 28. Nothing was estimated.')

def n_forecast(s, config):
    forecast, why = model.predict(s['history'], s['target']); steps = s['steps']
    steps.append({'title': '3. Make the forecast (our model)', 'detail': f'{why["kind"].capitalize()}. Reference days: {", ".join(why["reference_days"])} (weights {why["weights"]}).'})
    return {'forecast': forecast, 'why': why, 'hours': sorted(forecast), 'steps': steps, 'path': s['path'] + ['forecast']}

def n_check(s, config):
    results, errors = model.rolling_backtest({d: v for d, v in s['history'].items() if d < s['target']}, BACKTEST_DAYS)
    if len(errors) < 100: raise DataUnavailable('Not enough recent days to measure how accurate the method has been.')
    lo, hi = model.band(errors); acc = model.summarize(results); base = acc['baseline_mean_mape_pct']; steps = s['steps']
    steps.append({'title': '4. Check itself (accuracy over recent days)', 'detail': f'Re-ran the method on each of the last {acc["days"]} days using only earlier data. Average hourly error {acc["mean_mape_pct"]}%'
                  + (f' versus {base}% for simply repeating the same day last week; better on {acc["beats_baseline_days"]} of {acc["paired_days"]} days.' if base is not None else '.') + ' The range below comes from these errors.'})
    return {'results': results, 'errors': errors, 'lo': lo, 'hi': hi, 'acc': acc, 'base': base, 'steps': steps, 'path': s['path'] + ['self_check']}

def n_compare(s, config):
    region, target, forecast, hours, history, sources, steps = s['region'], s['target'], s['forecast'], s['hours'], s['history'], list(s['sources']), s['steps']
    published, pub_note = None, None
    try:
        published = providers.load_published_forecast(target, region); sources.append(published['source'])
    except DataUnavailable as e: pub_note = str(e)
    energy = cmp = None
    if published and len(published['points']) >= 23:
        pub_avg = st.mean(p['mw'] for p in published['points']); typical = st.mean(st.mean(v.values()) for v in history.values())
        energy = {'ratio': round(pub_avg / typical, 4), 'published_avg_mw': round(pub_avg, 1), 'typical_avg_mw': round(typical, 1), 'basis': f'CAISO {published["market"]} forecast average for the day divided by the average of the last {len(history)} days of actual demand'}
    if published:
        ph = {p['hour']: p['mw'] for p in published['points']}; common = [h for h in hours if h in ph]
        if common:
            pk = max(common, key=lambda h: ph[h]); mine = max(common, key=lambda h: forecast[h])
            cmp = {'market': published['market'], 'mean_abs_gap_pct': round(st.mean(abs(forecast[h] - ph[h]) / ph[h] * 100 for h in common), 2), 'published_peak_mw': round(ph[pk], 1), 'published_peak_hour': pk, 'peak_gap_pct': round((forecast[mine] - ph[pk]) / ph[pk] * 100, 2), 'points': [{'hour': h, 'mw': round(ph[h], 1)} for h in common]}
    steps.append({'title': '5. Compare with CAISO\'s published forecast (tool: CAISO OASIS)', 'detail': (f'CAISO {published["market"]} forecast found. Average gap between the two {cmp["mean_abs_gap_pct"]}%.' if cmp else (pub_note or 'No overlapping hours.') + ' Comparison skipped.')})
    return {'published': published, 'pub_note': pub_note, 'cmp': cmp, 'energy': energy, 'sources': sources, 'steps': steps, 'path': s['path'] + ['compare']}

def n_summary(s, config):
    region, target, forecast, hours, lo, hi, acc, base, cmp = s['region'], s['target'], s['forecast'], s['hours'], s['lo'], s['hi'], s['acc'], s['base'], s['cmp']
    peak_h = max(hours, key=lambda h: forecast[h])
    curve = [{'hour': h, 'mw': round(forecast[h], 1), 'low': round(forecast[h] * lo, 1), 'high': round(forecast[h] * hi, 1)} for h in hours]
    facts = {'area': REGIONS[region], 'date': str(target), 'expected_peak_mw': round(forecast[peak_h]), 'peak_hour': fmt_hour(peak_h), 'peak_range_mw': [round(forecast[peak_h] * lo), round(forecast[peak_h] * hi)],
             'range_meaning': 'about 80% of recent hours landed inside the hourly range', 'method_recent_error_pct': acc['mean_mape_pct'], 'same_day_last_week_error_pct': base,
             'days_method_beat_last_week': f'{acc["beats_baseline_days"]} of {acc["paired_days"]}' if base is not None else None,
             'caiso_published': None if not cmp else {'peak_mw': round(cmp['published_peak_mw']), 'peak_hour': fmt_hour(cmp['published_peak_hour']), 'average_gap_pct': cmp['mean_abs_gap_pct']}, 'temperature_used': False}
    text = (f'{target:%A %b %d}: expected peak about {mw(forecast[peak_h])} around {fmt_hour(peak_h)} (typical range {mw(forecast[peak_h] * lo)} to {mw(forecast[peak_h] * hi)}). '
            f'Over the last {acc["days"]} days this method was off by {acc["mean_mape_pct"]}% per hour on average' + (f', versus {base}% for repeating the same day last week.' if base is not None else '.') +
            (f' CAISO\'s own {cmp["market"]} forecast peaks at {mw(cmp["published_peak_mw"])} around {fmt_hour(cmp["published_peak_hour"])}.' if cmp else ' CAISO has not published a forecast for this date yet.') + ' Temperature is not used.')
    actual = s['history'].get(target) if target < s['t0'] else None
    if actual:
        ah = [h for h in hours if h in actual and actual[h] > 0]; apk = max(actual, key=actual.get)
        hourly = st.mean(abs(actual[h] - forecast[h]) / actual[h] * 100 for h in ah) if ah else None
        pk_err = (forecast[peak_h] - actual[apk]) / actual[apk] * 100
        text = (f'{target:%A %b %d} (a past day): the actual peak was {mw(actual[apk])} around {fmt_hour(apk)}. Using only days before it, this method would have forecast {mw(forecast[peak_h])} around {fmt_hour(peak_h)}, '
                f'so the peak was off by {pk_err:+.1f}%' + (f' and the average hourly miss was {hourly:.1f}%.' if hourly is not None else '.') +
                (f' CAISO\'s own {cmp["market"]} forecast peaked at {mw(cmp["published_peak_mw"])} around {fmt_hour(cmp["published_peak_hour"])}.' if cmp else ' CAISO\'s own forecast for this day was not available.') + ' Temperature is not used.')
        facts['past_day_check'] = {'actual_peak_mw': round(actual[apk]), 'forecast_peak_mw': round(forecast[peak_h]), 'peak_error_pct': round(pk_err, 1)}
    if target > s['t0'] + timedelta(days=7): text += ' This date is more than 7 days ahead: the accuracy figures above were measured for next-day forecasts, so treat this as a rough estimate.'; facts['beyond_7_days'] = True
    return {'peak_h': peak_h, 'curve': curve, 'facts': facts, 'text': text, 'path': s['path'] + ['summary']}

def after_summary(s, config):
    """Conditional edge: only call a language model if one is configured and the caller allows it."""
    c = _cfg(config); w = c.get('writer')
    if w is None and c.get('use_llm', True): w = c['writer'] = LLMWriter()
    return 'explain' if (w is not None and getattr(w, 'enabled', False)) else 'finish'

def n_explain(s, config):
    steps = s['steps']; explanation = ''
    try:
        w = _cfg(config).get('writer') or LLMWriter()          # build here too: a node may get its own copy of the config
        explanation = w.explain(s['facts'])
    except Exception as e: steps.append({'title': '(AI explanation skipped)', 'detail': f'{type(e).__name__}: {str(e)[:140]}. The plain summary is shown instead.'})
    return {'explanation': explanation, 'steps': steps, 'path': s['path'] + ['explain']}

def n_finish(s, config):
    region, target, forecast, curve, peak_h, lo, hi, acc, history, steps, explanation = s['region'], s['target'], s['forecast'], s['curve'], s['peak_h'], s['lo'], s['hi'], s['acc'], s['history'], s['steps'], s.get('explanation', '')
    steps.append({'title': '6. Write the summary', 'detail': 'An AI model wrote the explanation from the numbers above only.' if explanation else 'Template summary (no language-model text was used).'})
    same_week = history.get(target - timedelta(days=7))
    recent = [{'date': str(d), 'peak_mw': round(max(v.values()), 1), 'mean_mw': round(sum(v.values()) / len(v), 1)} for d, v in sorted(history.items())]
    is_past = target < s['t0']; actual_day = history.get(target) if is_past else None
    period = []
    for k in (range(max((target - s['t0']).days, 6) + 1) if not is_past else []):
        d = s['t0'] + timedelta(days=k)
        try: f, _ = model.predict(history, d)
        except model.NotEnoughHistory: continue
        pk = max(f.values()); period.append({'date': str(d), 'weekday': f'{d:%a}', 'peak_mw': round(pk, 1), 'mean_mw': round(sum(f.values()) / len(f), 1), 'low': round(pk * lo, 1), 'high': round(pk * hi, 1)})
    result = {'is_past': is_past, 'actual_curve': None if not actual_day else [{'hour': h, 'mw': round(actual_day[h], 1)} for h in sorted(actual_day)], 'period': period, 'area': region, 'area_label': REGIONS[region], 'date': str(target), 'weekday': f'{target:%A}', 'curve': curve, 'peak_hour': peak_h, 'peak_mw': round(forecast[peak_h], 1), 'peak_range_mw': [round(forecast[peak_h] * lo), round(forecast[peak_h] * hi)],
              'last_week_curve': None if not same_week else [{'hour': h, 'mw': round(same_week[h], 1)} for h in sorted(same_week)], 'published': s['cmp'], 'energy': s['energy'], 'accuracy': acc, 'accuracy_days': s['results'], 'history': recent, 'summary': s['text'],
              'explanation': explanation, 'mode': 'AI-written explanation' if explanation else 'template summary', 'steps': steps, 'sources': s['sources'], 'model': s['why'], 'engine': 'LangGraph: ' + ' > '.join(s['path'] + ['finish']),
              'limits': 'This is a statistical baseline from past demand and the calendar. It does not use temperature or other drivers. CAISO\'s forecast may be better; the accuracy numbers above show how this method has actually done. The busiest hour is the hardest part to call when demand is flat through the day.'}
    return {'result': result}

def build_graph():
    g = StateGraph(FState)
    for name, fn in (('plan', n_plan), ('get_history', n_history), ('abort', n_abort), ('forecast', n_forecast), ('self_check', n_check), ('compare', n_compare), ('summary', n_summary), ('explain', n_explain), ('finish', n_finish)): g.add_node(name, fn)
    g.add_edge(START, 'plan'); g.add_edge('plan', 'get_history')
    g.add_conditional_edges('get_history', after_history, {'forecast': 'forecast', 'abort': 'abort'}); g.add_edge('abort', END)
    g.add_edge('forecast', 'self_check'); g.add_edge('self_check', 'compare'); g.add_edge('compare', 'summary')
    g.add_conditional_edges('summary', after_summary, {'explain': 'explain', 'finish': 'finish'}); g.add_edge('explain', 'finish'); g.add_edge('finish', END)
    return g.compile()

_GRAPH = None
def graph():
    global _GRAPH
    if _GRAPH is None: _GRAPH = build_graph()
    return _GRAPH

def run_forecast(region=REGION, target=None, use_llm=True, writer=None):
    out = graph().invoke({'region': region, 'target': target, 'steps': [], 'path': []},
                         config={'run_name': 'demand-desk-forecast', 'tags': ['forecast', region], 'metadata': {'region': region, 'target': str(target or '')}, 'configurable': {'writer': writer, 'use_llm': use_llm}})
    return out['result']
