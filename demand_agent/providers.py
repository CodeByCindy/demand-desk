"""CAISO OASIS client with provenance (URL, retrieval time, SHA-256) and a short-lived raw-response cache.
Only oasis.caiso.com over HTTPS is allowed. If CAISO is unavailable the caller gets DataUnavailable: nothing is invented."""
import csv, hashlib, io, json, math, threading, time, urllib.error, urllib.parse, urllib.request, zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from .data import TZ

try:
    import truststore; truststore.inject_into_ssl()   # use the operating system's certificate store
except ImportError:
    pass
BASE = Path(__file__).resolve().parent.parent
CACHE = BASE / 'cache'
CAISO = 'https://oasis.caiso.com/oasisapi/SingleZip'
_LOCK = threading.RLock(); _LAST = 0.0; _BUDGET = threading.local()

class DataUnavailable(ValueError): pass
def set_deadline(seconds=300): _BUDGET.end = time.monotonic() + seconds
def remaining(): return getattr(_BUDGET, 'end', time.monotonic() + 300) - time.monotonic()
def now_utc(): return datetime.now(timezone.utc)
def parse_time(s):
    try: v = datetime.fromisoformat(s.replace('Z', '+00:00'))
    except (ValueError, AttributeError) as e: raise DataUnavailable('Provider timestamp is invalid') from e
    if v.tzinfo is None: raise DataUnavailable('Provider timestamp has no timezone offset')
    return v.astimezone(timezone.utc)

class _Redirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        t = urllib.parse.urlparse(newurl)
        if t.scheme != 'https' or t.hostname != 'oasis.caiso.com': raise DataUnavailable('Redirect left the approved host')
        return super().redirect_request(req, fp, code, msg, headers, newurl)

def fetch(url, ttl=3600, timeout=40):
    u = urllib.parse.urlparse(url)
    if u.scheme != 'https' or u.hostname != 'oasis.caiso.com': raise DataUnavailable('Unapproved data host')
    key = hashlib.sha256(url.encode()).hexdigest(); path = CACHE / (key + '.bin'); meta = CACHE / (key + '.json')
    with _LOCK:
        if remaining() <= 0: raise DataUnavailable('Time budget exceeded; nothing was substituted.')
        if path.exists() and meta.exists():
            m = json.loads(meta.read_text())
            if 0 <= (now_utc() - parse_time(m['retrieved_at'])).total_seconds() < ttl:
                raw = path.read_bytes()
                if hashlib.sha256(raw).hexdigest() == m['sha256']: return raw, m
        global _LAST
        wait = 5 - (time.monotonic() - _LAST)          # CAISO asks for spaced requests
        if wait > remaining(): raise DataUnavailable('CAISO rate-limit wait exceeds the time budget')
        if wait > 0: time.sleep(wait)
        _LAST = time.monotonic()
        req = urllib.request.Request(url, headers={'User-Agent': 'DemandDeskSimple/1.0 (educational)'})
        try:
            with urllib.request.build_opener(_Redirect()).open(req, timeout=min(timeout, max(.1, remaining()))) as r: raw = r.read(30_000_001)
            if len(raw) > 30_000_000: raise DataUnavailable('Response too large')
        except (urllib.error.URLError, TimeoutError, OSError) as e: raise DataUnavailable('CAISO is unavailable. No replacement data was generated.') from e
        m = {'url': url, 'retrieved_at': now_utc().isoformat(timespec='seconds'), 'sha256': hashlib.sha256(raw).hexdigest()}
        CACHE.mkdir(exist_ok=True); path.write_bytes(raw); meta.write_text(json.dumps(m)); return raw, m

def oasis_url(start, end, market):
    """Local dates [start, end): end is exclusive."""
    def utc(d): return datetime.combine(d, datetime.min.time(), TZ).astimezone(timezone.utc).strftime('%Y%m%dT%H:%M-0000')
    return CAISO + '?' + urllib.parse.urlencode({'queryname': 'SLD_FCST', 'market_run_id': market, 'resultformat': 6, 'startdatetime': utc(start), 'enddatetime': utc(end), 'version': 1})

def parse_oasis(raw):
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            if len(z.infolist()) > 16 or sum(i.file_size for i in z.infolist()) > 60_000_000: raise DataUnavailable('Archive exceeds limits')
            rows = []
            for i in z.infolist():
                if i.filename.lower().endswith('.csv'): rows.extend(csv.DictReader(io.StringIO(z.read(i).decode('utf-8-sig'))))
            if not rows: raise DataUnavailable('CAISO has not published records for this request.')
            return rows
    except zipfile.BadZipFile as e: raise DataUnavailable('CAISO returned an invalid archive') from e

def intervals(rows, region, day, market):
    """One complete local day of hourly MW, or DataUnavailable. Missing hours are never filled."""
    sel = {}
    for r in rows:
        if r.get('TAC_AREA_NAME') != region or r.get('OPR_DT') != day.isoformat() or r.get('MARKET_RUN_ID') != market: continue
        s = parse_time(r['INTERVALSTARTTIME_GMT']); e = parse_time(r['INTERVALENDTIME_GMT']); mw = float(r['MW'])
        if s.astimezone(TZ).date() != day: continue
        if e - s != timedelta(hours=1) or not math.isfinite(mw) or mw < 0: raise DataUnavailable('Interval failed duration or numeric checks')
        if s.isoformat() in sel and sel[s.isoformat()]['mw'] != mw: raise DataUnavailable('Conflicting duplicate interval')
        sel[s.isoformat()] = {'start': s.isoformat(), 'local': s.astimezone(TZ).isoformat(), 'hour': s.astimezone(TZ).hour, 'mw': mw}
    data = sorted(sel.values(), key=lambda p: p['start'])
    d0 = datetime.combine(day, datetime.min.time(), TZ).astimezone(timezone.utc); d1 = datetime.combine(day + timedelta(days=1), datetime.min.time(), TZ).astimezone(timezone.utc)
    need = int((d1 - d0).total_seconds() / 3600)
    if len(data) != need or any(parse_time(p['start']) != d0 + timedelta(hours=i) for i, p in enumerate(data)): raise DataUnavailable('Incomplete CAISO day; not filled')
    return data

def load_actuals(first, last, region):
    """Actual hourly demand for local dates first..last (inclusive). Returns ({date: points}, sources). Incomplete days are skipped."""
    rows, sources, d = [], [], first
    while d <= last:
        e = min(d + timedelta(days=7), last + timedelta(days=1))
        raw, m = fetch(oasis_url(d, e, 'ACTUAL'), ttl=3600); rows += parse_oasis(raw)
        sources.append(dict(m, product='SLD_FCST ACTUAL', range=[str(d), str(e - timedelta(days=1))], area=region)); d = e
    days, skipped = {}, []
    d = first
    while d <= last:
        try: days[d] = intervals(rows, region, d, 'ACTUAL')
        except DataUnavailable: skipped.append(str(d))
        d += timedelta(days=1)
    return days, sources, skipped

def load_published_forecast(day, region):
    """CAISO's own forecast for a future day (DAM, else 2DA, else 7DA), labelled with the horizon that was found."""
    errors = []
    for market in ('DAM', '2DA', '7DA'):
        try:
            raw, m = fetch(oasis_url(day, day + timedelta(days=1), market), ttl=900)
            return {'market': market, 'points': intervals(parse_oasis(raw), region, day, market), 'source': dict(m, product='SLD_FCST ' + market, area=region)}
        except DataUnavailable as e: errors.append(str(e))
    raise DataUnavailable('CAISO has not published a complete forecast for this date yet.')
