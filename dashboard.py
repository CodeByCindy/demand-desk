"""Local dashboard. Start: python dashboard.py  then open http://127.0.0.1:8790/"""
import argparse, json, threading, time
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
from demand_agent.agent import run_forecast, InputError
from demand_agent.data import REGIONS, REGION, default_date, today
from demand_agent.providers import DataUnavailable
from demand_agent.model import NotEnoughHistory, day_kind
from demand_agent.memory import Memory
from demand_agent import providers, ask, cities
from demand_agent.llm_writer import stack_status

ROOT = Path(__file__).resolve().parent
try:                                   # keys live in .env (never committed); optional
    from dotenv import load_dotenv; load_dotenv(ROOT / '.env')
except ImportError: pass
import os; os.environ.setdefault('LANGSMITH_PROJECT', 'demand-desk')
if not os.getenv('LANGSMITH_API_KEY'): os.environ['LANGSMITH_TRACING'] = 'false'   # no key: do not try to trace
LOCK = threading.Lock()
MEM = Memory()
_FC = {}   # (region, date) -> (time, result): reuse a forecast made in the last 10 minutes so the city view does not log it again

def do_forecast(region, target):
    """Fill in what actually happened for past forecasts, make the new forecast, log it, and attach related notes from memory."""
    hit = _FC.get((region, target))
    if hit and time.time() - hit[0] < 600: return hit[1]
    try: MEM.resolve_pending(providers.load_actuals)
    except Exception: pass
    r = run_forecast(region, target, use_llm=True)
    if not r.get('is_past'): MEM.log_forecast(r)      # a replay of a past day is not an as-issued forecast
    r['related_notes'] = MEM.search(f"{r['area_label']} {r['weekday']} {day_kind(target)} forecast error accuracy", k=3)
    _FC[(region, target)] = (time.time(), r)
    return r

def do_city_view(args):
    """Past city data for an area/category/year. With a forecast date, also run the grid forecast and scale the numbers (an estimate)."""
    target = date.fromisoformat(args['date']) if args.get('date') else None
    if target and not today() <= target <= today() + timedelta(days=30): raise ValueError('Choose a date from today to 30 days ahead')
    ratio, fc, note = None, None, None
    if target:
        if not LOCK.acquire(blocking=False): raise BlockingIOError('A forecast is already running. Please wait.')
        try:
            fc = do_forecast(cities.BAY_GRID_AREA, target)
            if fc.get('energy'): ratio = fc['energy']['ratio']
            else: note = 'CAISO has not published a forecast for this date yet, so there is nothing to scale by. Showing published history only.'
        except (InputError, DataUnavailable, NotEnoughHistory) as e: note = f'Grid forecast unavailable ({e}). Showing published history only.'
        finally: LOCK.release()
    v = cities.view(args.get('area') or 'all', args.get('category') or None, args.get('year') or None, ratio)
    v['date'] = str(target) if target else None; v['scale_note'] = note
    v['forecast'] = None if not fc else {'summary': fc['summary'], 'peak_mw': fc['peak_mw'], 'peak_hour': fc['peak_hour'], 'area_label': fc['area_label'], 'energy': fc.get('energy'), 'mode': fc['mode']}
    return v

class Handler(BaseHTTPRequestHandler):
    def reply(self, status, payload, kind='application/json'):
        body = payload.encode() if isinstance(payload, str) else json.dumps(payload).encode()
        self.send_response(status); self.send_header('Content-Type', kind + '; charset=utf-8'); self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store'); self.send_header('X-Content-Type-Options', 'nosniff'); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        path = urlparse(self.path).path
        if path == '/': self.reply(200, (ROOT / 'static/index.html').read_text(), 'text/html')
        elif path == '/api/config': self.reply(200, {'regions': REGIONS, 'region': REGION, 'default_date': str(default_date()), 'min_date': str(today() - timedelta(days=28)), 'max_date': str(today() + timedelta(days=30)), 'suggestions': ask.starter_questions(), 'area_map': cities.area_map(), 'stack': stack_status()})
        elif path == '/api/city-config': self.reply(200, {'areas': cities.areas(), 'categories': cities.categories(), 'years': cities.years(), 'category': cities.default_category(), 'year': cities.years()[-1], 'outlines': cities.outlines(),
                                                          'min_date': str(today()), 'max_date': str(today() + timedelta(days=30)), 'default_date': str(default_date())})
        elif path == '/api/log': self.reply(200, {'log': MEM.log(30), 'regions': REGIONS})
        else: self.reply(404, {'error': 'Not found'})
    def do_POST(self):
        if self.path not in ('/api/forecast', '/api/ask', '/api/city-view'): return self.reply(404, {'error': 'Not found'})
        origin = self.headers.get('Origin')
        if origin and origin != 'http://' + self.headers.get('Host', ''): return self.reply(403, {'error': 'Cross-origin requests are not permitted'})
        try:
            args = json.loads(self.rfile.read(min(int(self.headers.get('Content-Length', '0')), 4096)))
            if self.path == '/api/forecast': region = args.get('region', REGION); target = date.fromisoformat(args.get('date') or str(default_date()))
            elif self.path == '/api/ask':
                question = str(args.get('question', '')).strip()
                if not 3 <= len(question) <= 300: raise ValueError('Question must be 3-300 characters')
        except (ValueError, TypeError, json.JSONDecodeError, AttributeError) as e: return self.reply(422, {'error': str(e) or 'Invalid request'})
        if self.path == '/api/city-view':
            try: return self.reply(200, do_city_view(args))
            except BlockingIOError as e: return self.reply(429, {'error': str(e)})
            except (ValueError, InputError, DataUnavailable, NotEnoughHistory) as e: return self.reply(422, {'error': str(e)})
            except Exception:
                import traceback; traceback.print_exc(); return self.reply(500, {'error': 'Unexpected local error. See the terminal.'})
        if not LOCK.acquire(blocking=False): return self.reply(429, {'error': 'A forecast is already running. Please wait.'})
        try:
            self.reply(200, do_forecast(region, target) if self.path == '/api/forecast' else ask.answer(question, MEM, do_forecast))
        except (InputError, DataUnavailable, NotEnoughHistory) as e: self.reply(422, {'error': str(e)})
        except Exception:
            import traceback; traceback.print_exc(); self.reply(500, {'error': 'Unexpected local error. See the terminal.'})
        finally: LOCK.release()
    def log_message(self, *a): pass

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--port', type=int, default=int(os.getenv('PORT', 8790))); p.add_argument('--host', default=os.getenv('HOST') or ('0.0.0.0' if os.getenv('PORT') else '127.0.0.1')); a = p.parse_args()
    k = stack_status(); print(f'Demand Desk (simple): http://{a.host}:{a.port}/   Ctrl+C to stop')
    print(f'  Framework: {k["framework"]}  |  Model: {k["model"] or "none (rules + template text)"}  |  LangSmith tracing: ' + (f'on, project "{k["project"]}"' if k['tracing'] else 'off'))
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()
