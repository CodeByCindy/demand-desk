"""City and county tools. Past, published consumption only: UCLA/BayREN Bay Area Energy Atlas (cities, PG&E-metered, 2015-2021)
and California Energy Commission county tables (1990-2024). Nothing here is forecast from city data; the only date-dependent
number is an optional scale factor taken from the grid forecast, and it is labelled as an estimate wherever it is used."""
import json, math, re
from calendar import isleap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BAY_GRID_AREA = 'PGE-TAC'
_CACHE = {}
# The Census place point for San Francisco includes the offshore Farallon Islands (lon -123.03), which puts it in the ocean on the map.
# Replaced with the downtown location. Display position only; no consumption value depends on it.
COORD_FIX = {'San Francisco': (37.7749, -122.4194)}

def _load():
    if not _CACHE:
        _CACHE['city'] = json.loads((ROOT / 'data/city-consumption.json').read_text())
        _CACHE['cec'] = json.loads((ROOT / 'data/cec-consumption.json').read_text())
        c = _CACHE['city']
        for x in c['cities']:
            if x['name'] in COORD_FIX: x['lat'], x['lon'] = COORD_FIX[x['name']]
        _CACHE['cities'] = {x['name']: x for x in c['cities']}
        _CACHE['rec'] = {(r['city'], r['year'], r['category']): r for r in c['records']}
    return _CACHE

def years(): return list(_load()['city']['years'])
def categories(): return list(_load()['city']['categories'])
def counties():
    n = {}
    for c in _load()['city']['cities']: n[c['county']] = n.get(c['county'], 0) + 1
    return sorted(n, key=lambda k: (-n[k], k))
def city_names(): return sorted(_load()['cities'])

def areas():
    c = _load()['city']['cities']; n = {}
    for x in c: n[x['county']] = n.get(x['county'], 0) + 1
    return [{'key': 'all', 'label': f'Whole Bay Area ({len(c)} cities)', 'n': len(c)}] + [{'key': k, 'label': f'{k} County ({n[k]} cities)', 'n': n[k]} for k in counties()]

def default_category(year=None):
    """The category with the most published cities, because there is no all-category total."""
    year = year or years()[-1]; d = _load()
    return max(categories(), key=lambda cat: sum(1 for n in d['cities'] if d['rec'].get((n, year, cat), {}).get('status') == 'published'))

def _ranks(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i]); r = [0.0] * len(vals); i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]: j += 1
        for k in range(i, j + 1): r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r

def spearman(a, b):
    if len(a) < 5: return None
    ra, rb = _ranks(a), _ranks(b); ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb)); den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return round(num / den, 3) if den else None

def _members(area):
    cs = _load()['city']['cities']
    if area in (None, '', 'all'): return list(cs)
    got = [c for c in cs if c['county'].lower() == str(area).lower()]
    if not got: raise ValueError(f'Unknown area: {area}')
    return got

def view(area='all', category=None, year=None, ratio=None):
    """Ranked cities for an area, category and year. ratio (optional) = forecast-day level vs a typical day, from the grid forecast."""
    d = _load(); year = int(year or years()[-1]); category = category or default_category(year)
    if year not in years(): raise ValueError(f'No data for {year}. Available: {years()[0]} to {years()[-1]}')
    if category not in categories(): raise ValueError(f'Unknown category: {category}')
    members = _members(area); days = 366 if isleap(year) else 365; rows = []
    for c in members:
        r = d['rec'].get((c['name'], year, category)) or {'status': 'unavailable', 'gwh': None}
        g = r['gwh'] if r['status'] == 'published' else None
        rows.append({'name': c['name'], 'county': c['county'], 'lat': c['lat'], 'lon': c['lon'], 'status': 'published' if g is not None else ('masked' if r['status'] == 'masked' else 'unavailable'),
                     'gwh': g, 'gwh_per_day': None if g is None else round(g / days, 4), 'est_gwh_on_date': None if g is None or ratio is None else round(g / days * ratio, 4)})
    pub = sorted([x for x in rows if x['gwh'] is not None], key=lambda x: -x['gwh']); tot = sum(x['gwh'] for x in pub)
    for i, x in enumerate(pub): x['rank'] = i + 1; x['share_pct'] = round(x['gwh'] / tot * 100, 1) if tot else None
    for x in rows:
        x.setdefault('rank', None); x.setdefault('share_pct', None)
    rows.sort(key=lambda x: (x['rank'] is None, x['rank'] or 0, x['name']))
    stab = None
    prev = year - 1
    if prev in years():
        both = [x for x in pub if (r := d['rec'].get((x['name'], prev, category))) and r['status'] == 'published']
        if len(both) >= 5:
            s = spearman([x['gwh'] for x in both], [d['rec'][(x['name'], prev, category)]['gwh'] for x in both])
            stab = {'compared_with': prev, 'cities': len(both), 'spearman': s}
    return {'area': area or 'all', 'area_label': 'Whole Bay Area' if area in (None, '', 'all') else f'{members[0]["county"]} County', 'category': category, 'year': year, 'units': 'GWh',
            'cities': rows, 'published_n': len(pub), 'total_n': len(rows), 'subtotal_gwh': round(tot, 2), 'rank_stability': stab, 'grid_area': BAY_GRID_AREA, 'ratio': ratio,
            'caveats': list(d['city']['limitations']) + ['Map positions are city centers; San Francisco is placed downtown because its Census point includes offshore islands. County outlines include bay water.', 'Cities with no figure are either masked by the publisher for privacy or have incomplete months; they are not zero and are left out of the ranking and subtotal.',
                                                    'The subtotal covers only the cities shown with a figure and only the selected building category.'],
            'source': {'name': 'UCLA/BayREN Bay Area Energy Atlas', 'license': d['city']['provenance']['license'], 'doi': d['city']['provenance']['doi'], 'retrieved_at': d['city']['provenance']['retrieved_at']}}

def city_profile(name, year=None):
    d = _load(); c = d['cities'].get(name)
    if not c: raise ValueError(f'Unknown city: {name}')
    year = int(year or years()[-1]); rows = []
    for cat in categories():
        r = d['rec'].get((name, year, cat))
        if r and r['status'] == 'published':
            v = view('all', cat, year); rank = next((x['rank'] for x in v['cities'] if x['name'] == name), None)
            rows.append({'category': cat, 'gwh': r['gwh'], 'rank': rank, 'of': v['published_n']})
    return {'city': name, 'county': c['county'], 'year': year, 'rows': sorted(rows, key=lambda x: -x['gwh']), 'categories_hidden': len(categories()) - len(rows)}

def county_trend(county):
    """County electricity use by year (CEC, all utilities). Returns None-safe summary."""
    cec = _load()['cec']['county']; key = str(county).upper()
    if key not in cec: raise ValueError(f'No county data for {county}')
    s = {int(y): v for y, v in cec[key].items() if v is not None}; ys = sorted(s)
    last = ys[-1]; out = {'county': key.title(), 'years': ys, 'gwh': [round(s[y], 1) for y in ys], 'latest_year': last, 'latest_gwh': round(s[last], 1),
                         'peak_year': max(s, key=s.get), 'peak_gwh': round(max(s.values()), 1)}
    for n in (5, 10, 20):
        if last - n in s: out[f'change_{n}y_pct'] = round((s[last] / s[last - n] - 1) * 100, 1)
    out['source'] = 'California Energy Commission electricity consumption by county (all utilities), annual GWh'
    return out

def find_cities(text):
    q = ' ' + re.sub(r'[^a-z0-9& ]+', ' ', text.lower()) + ' '; found = []
    for n in sorted(_load()['cities'], key=lambda s: -len(s)):
        if (' ' + n.lower() + ' ') in q and not any(n.lower() in f.lower() for f in found): found.append(n)
    return found

def find_county(text):
    q = ' ' + re.sub(r'[^a-z0-9& ]+', ' ', text.lower()) + ' '
    for k in sorted(counties(), key=lambda s: -len(s)):
        if (' ' + k.lower() + ' ') in q: return k
    return None

def find_category(text):
    q = text.lower().replace('-', ' ')
    for k in categories():
        if k.lower().replace('-', ' ') in q: return k
    for word, cat in (('home', 'Single-Family'), ('house', 'Single-Family'), ('residential', 'Single-Family'), ('apartment', 'Multi-Family'), ('office', 'Commercial'), ('business', 'Commercial'),
                      ('factory', 'Industrial'), ('farm', 'Agricultural'), ('school', 'Institutional')):
        if word in q: return cat
    return None

def outlines():
    """Simplified county outlines (orientation only) with provenance."""
    if 'out' not in _CACHE: _CACHE['out'] = json.loads((ROOT / 'data/bay-counties.json').read_text())
    return _CACHE['out']

def area_map():
    """California county outlines plus which counties mostly/partly belong to each grid area (an approximation, see provenance)."""
    if 'am' not in _CACHE: _CACHE['am'] = json.loads((ROOT / 'data/ca-areas.json').read_text())
    return _CACHE['am']
