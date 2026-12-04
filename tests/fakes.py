"""Constructed CAISO-style responses for offline tests. Values are made up for testing only and are never shown as real data."""
import csv, io, math, zipfile
from datetime import datetime, timedelta, timezone
from demand_agent.data import TZ

def shape(h): return 20000 + 6000 * math.exp(-((h - 17) ** 2) / 18) + 1500 * math.sin(h / 24 * 2 * math.pi)
WEEK = {0: 1.0, 1: 1.03, 2: 1.04, 3: 1.03, 4: 0.99, 5: 0.9, 6: 0.86}
def demand(d, h, noise=0.0, growth=0.0, origin=None):
    g = 1 + growth * ((d - origin).days if origin else 0)
    return shape(h) * WEEK[d.weekday()] * g * (1 + noise)

def zipped(rows):
    buf = io.StringIO(); w = csv.writer(buf)
    w.writerow(['OPR_DT', 'MARKET_RUN_ID', 'TAC_AREA_NAME', 'INTERVALSTARTTIME_GMT', 'INTERVALENDTIME_GMT', 'MW'])
    w.writerows(rows); out = io.BytesIO()
    with zipfile.ZipFile(out, 'w') as z: z.writestr('x.csv', buf.getvalue())
    return out.getvalue()

def day_rows(d, market, fn, region='CA ISO-TAC'):
    s0 = datetime.combine(d, datetime.min.time(), TZ).astimezone(timezone.utc)
    n = int((datetime.combine(d + timedelta(days=1), datetime.min.time(), TZ).astimezone(timezone.utc) - s0).total_seconds() / 3600)
    fmt = '%Y-%m-%dT%H:%M:%S-00:00'
    return [[d.isoformat(), market, region, (s0 + timedelta(hours=i)).strftime(fmt), (s0 + timedelta(hours=i + 1)).strftime(fmt), fn(d, (s0 + timedelta(hours=i)).astimezone(TZ).hour)] for i in range(n)]

def make_fetch(today, actual_fn, published_fn=None, missing=()):
    """A stand-in for providers.fetch. `missing` = dates with no ACTUAL rows (an incomplete day)."""
    from urllib.parse import urlparse, parse_qs
    from demand_agent.providers import DataUnavailable
    def fake(url, ttl=0, timeout=0):
        q = parse_qs(urlparse(url).query); market = q['market_run_id'][0]
        s = datetime.strptime(q['startdatetime'][0], '%Y%m%dT%H:%M-0000').replace(tzinfo=timezone.utc).astimezone(TZ).date()
        e = datetime.strptime(q['enddatetime'][0], '%Y%m%dT%H:%M-0000').replace(tzinfo=timezone.utc).astimezone(TZ).date()
        rows, d = [], s
        while d < e:
            from demand_agent.data import REGIONS
            for reg in REGIONS:
                if market == 'ACTUAL' and d not in missing and d < today: rows += day_rows(d, 'ACTUAL', actual_fn, reg)
                elif market == 'DAM' and published_fn: rows += day_rows(d, market, published_fn, reg)
            d += timedelta(days=1)
        if not rows: raise DataUnavailable('no rows')
        return zipped(rows), {'url': url, 'retrieved_at': '2026-01-01T00:00:00+00:00', 'sha256': 'a' * 64}
    return fake
