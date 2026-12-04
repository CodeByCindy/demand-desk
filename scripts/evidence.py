"""Re-measures how accurate the forecast method has been, and writes the numbers to a JSON file.
Live mode downloads CAISO data (needs internet). With --cache-dir it uses only responses already saved by the dashboard (no network), so the result is reproducible.
Usage: python scripts/evidence.py --as-of 2026-12-02 --cache-dir cache --out evidence/accuracy-2026-12-02.json"""
import argparse, hashlib, json, statistics as st, sys
from datetime import date, timedelta
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from demand_agent import data, model, providers
from demand_agent.data import REGIONS
from demand_agent.agent import HISTORY_DAYS, BACKTEST_DAYS

def use_cache_only(cache_dir):
    def fetch(url, ttl=0, timeout=0):
        key = hashlib.sha256(url.encode()).hexdigest(); p, m = Path(cache_dir) / (key + '.bin'), Path(cache_dir) / (key + '.json')
        if not (p.exists() and m.exists()): raise providers.DataUnavailable('Not in the saved cache: ' + url)
        raw = p.read_bytes(); meta = json.loads(m.read_text())
        if hashlib.sha256(raw).hexdigest() != meta['sha256']: raise providers.DataUnavailable('Cache file does not match its saved hash')
        return raw, meta
    providers.fetch = fetch

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--as-of', required=True); ap.add_argument('--cache-dir'); ap.add_argument('--out', required=True); a = ap.parse_args()
    t0 = date.fromisoformat(a.as_of); data.today = lambda: t0; providers.set_deadline(3000)
    if a.cache_dir: use_cache_only(a.cache_dir)
    out = {'as_of': str(t0), 'history_days': HISTORY_DAYS, 'backtest_days': BACKTEST_DAYS, 'method': 'weighted same-weekday average of the last 4 weeks, holidays matched to Sundays/holidays; no weather', 'regions': {}}
    for region in REGIONS:
        try:
            days, sources, skipped = providers.load_actuals(t0 - timedelta(days=HISTORY_DAYS), t0 - timedelta(days=1), region)
            hist = {d: model.as_hours(p) for d, p in days.items()}
            results, errors = model.rolling_backtest(hist, BACKTEST_DAYS); s = model.summarize(results); lo, hi = model.band(errors)
            out['regions'][region] = {'label': REGIONS[region], 'complete_days': len(hist), 'skipped_days': skipped, 'backtest_hourly_points': len(errors), 'summary': s, 'band_low_high': [round(lo, 4), round(hi, 4)], 'per_day': results}
        except (providers.DataUnavailable, model.NotEnoughHistory) as e: out['regions'][region] = {'label': REGIONS[region], 'error': str(e)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(out, indent=2)); print(json.dumps({k: (v.get('summary') or v.get('error')) for k, v in out['regions'].items()}, indent=1, default=str))
if __name__ == '__main__': main()
