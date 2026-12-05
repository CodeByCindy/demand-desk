"""Free-text questions as a LangGraph graph: guard (refuse places we have no data for) -> route (a LangChain chat model picks a tool; rules are the fallback) -> run the tool -> finish.
The model only chooses a tool and its arguments. Tools (qtools.py) compute the answer and write the caveats, so numbers and limits never depend on the model."""
import re
from datetime import date, datetime, timedelta
from .data import REGIONS, today
from . import cities
from typing import Any, TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from .qtools import build_tools, suggest, _table
from .llm_writer import get_chat_model, model_name

AREAS = [  # most specific first
    (('pg&e', 'pge', 'bay area', 'san francisco', 'oakland', 'san jose', 'silicon valley', 'northern california', 'north bay', 'east bay', 'south bay', 'peninsula', 'marin', 'napa', 'sonoma', 'fremont'), 'PGE-TAC'),
    (('los angeles', 'ladwp'), 'LADWP'),
    (('sdg&e', 'sdge', 'san diego'), 'SDGE-TAC'),
    (('southern california', 'sce', 'edison', 'orange county', 'inland empire', 'riverside', 'san bernardino', 'long beach', 'irvine', 'anaheim'), 'SCE-TAC'),
    (('caiso', 'california iso', 'statewide', 'whole grid', 'california'), 'CA ISO-TAC'),
]
CITY_WORDS = ('city', 'cities', 'town', 'towns', 'neighborhood', 'zip')
CITY_NAMES = ('san francisco', 'oakland', 'san jose', 'palo alto', 'berkeley', 'fremont', 'santa clara', 'sunnyvale', 'mountain view', 'hayward', 'richmond', 'los angeles', 'san diego', 'long beach', 'irvine', 'anaheim', 'riverside')
PEAK_WORDS = ('peak', 'highest', 'maximum', 'max', 'most', 'busiest', 'largest', 'biggest')
KNOWLEDGE_STARTS = ('what is', 'what are', "what's a", 'why', 'how is', 'how does', 'how accurate', 'how reliable', 'explain', 'define', 'what does')
MONTHS = {m: i + 1 for i, m in enumerate(['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'])}
WEEKDAYS = ['monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday']

def parse_date(q, t0):
    if 'day after tomorrow' in q: return t0 + timedelta(days=2), 'day after tomorrow'
    if 'day before yesterday' in q: return t0 - timedelta(days=2), 'day before yesterday'
    m = re.search(r'\bin (\d{1,2}) days?\b', q)
    if m: return t0 + timedelta(days=int(m[1])), f'in {m[1]} days'
    m = re.search(r'\b(?:in|within) (\d{1,2}) (week|month|year)s?\b', q)
    n, unit = (int(m[1]), m[2]) if m else (None, None)
    if re.search(r'\bnext year\b|\ba year from now\b|\bone year from now\b', q): n, unit = 1, 'year'
    elif re.search(r'\bnext month\b|\ba month from now\b', q): n, unit = 1, 'month'
    elif re.search(r'\bnext week\b|\ba week from now\b', q): n, unit = 1, 'week'
    m = re.search(r'\b(\d{1,2}) (day|week|month|year)s? ago\b', q)
    back = (int(m[1]), m[2]) if m else None
    if re.search(r'\blast year\b|\ba year ago\b', q): back = (1, 'year')
    elif re.search(r'\blast month\b|\ba month ago\b', q): back = (1, 'month')
    elif re.search(r'\blast week\b|\ba week ago\b', q): back = (1, 'week')
    if back:
        k, u = back
        if u == 'year':
            try: return t0.replace(year=t0.year - k), f'{k} year(s) ago'
            except ValueError: return t0.replace(year=t0.year - k, day=28), f'{k} year(s) ago'
        return t0 - timedelta(days={'day': 1, 'week': 7, 'month': 30}[u] * k), f'{k} {u}(s) ago'
    if unit == 'year':
        try: return t0.replace(year=t0.year + n), f'{n} year(s) ahead'
        except ValueError: return t0.replace(year=t0.year + n, day=28), f'{n} year(s) ahead'
    if unit == 'month': return t0 + timedelta(days=30 * n), f'about {n} month(s) ahead'
    if unit == 'week': return t0 + timedelta(days=7 * n), f'{n} week(s) ahead'
    if 'tomorrow' in q: return t0 + timedelta(days=1), 'tomorrow'
    if 'yesterday' in q: return t0 - timedelta(days=1), 'yesterday'
    if re.search(r'\btoday\b|\bnow\b|\bright now\b', q): return t0, 'today'
    m = re.search(r'(\d{4})-(\d{2})-(\d{2})', q)
    if m:
        try: return date(int(m[1]), int(m[2]), int(m[3])), 'date'
        except ValueError: pass
    m = re.search(r'\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+(\d{1,2})\b', q)
    if m:
        try:
            d = date(t0.year, MONTHS[m[1]], int(m[2]))
            return (d if d >= t0 - timedelta(days=30) else d.replace(year=t0.year + 1)), 'date'
        except ValueError: pass
    for i, w in enumerate(WEEKDAYS):
        if re.search(r'\b' + w + r'\b', q): return t0 + timedelta(days=(i - t0.weekday()) % 7), w
    return None, None


TREND_WORDS = ('trend', 'growth', 'grown', 'grow', 'changed', 'change', 'over the years', 'history', 'since', 'decade', 'declin', 'increas', 'over time', 'compared with')
RANK_WORDS = ('highest', 'most', 'which', 'rank', 'top', 'compare', 'largest', 'biggest', 'lowest', 'least', 'leading')
FORECAST_WORDS = ('forecast', 'predict', 'expected', 'will', 'tomorrow', 'today', 'tonight', 'peak')

OUTSIDE = ('seattle', 'portland', 'new york', 'texas', 'houston', 'dallas', 'austin', 'chicago', 'boston', 'miami', 'denver', 'phoenix', 'las vegas', 'nevada', 'oregon', 'washington state', 'arizona', 'florida', 'london',
           'tokyo', 'taiwan', 'japan', 'korea', 'vietnam', 'singapore', 'australia', 'brazil', 'france', 'spain', 'italy', 'uk', 'paris', 'beijing', 'shanghai', 'canada', 'toronto', 'mexico', 'india', 'china', 'germany', 'europe', 'new jersey', 'atlanta', 'detroit', 'minneapolis', 'utah', 'colorado', 'new mexico',
           'sacramento', 'fresno', 'bakersfield', 'stockton', 'modesto', 'santa barbara', 'redding', 'chico', 'palm springs', 'san luis obispo', 'santa cruz', 'monterey', 'smud', 'imperial valley', 'central valley')
IGNORE = {'california', 'bay', 'area', 'caiso', 'iso', 'pg&e', 'sce', 'gwh', 'mw', 'mwh', 'pacific', 'time', 'the', 'us', 'usa', 'united', 'states', 'county', 'jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec',
          'january', 'february', 'march', 'april', 'june', 'july', 'august', 'september', 'october', 'november', 'december', 'monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday', 'today', 'tomorrow',
          'thanksgiving', 'christmas', 'labor', 'memorial', 'day', 'new', 'year', 'years', 'i', 'ca'}
PLACE_RE = re.compile(r"\b(?:in|for|does|do|of|at|near|around|about|is|use|uses)\s+(?:the\s+)?((?:[A-Z][\w.&'-]*)(?:\s+[A-Z][\w.&'-]*){0,3})")

def unknown_places(question):
    """Places the question names that this agent has no data for (outside California, or in California but outside its coverage)."""
    q = ' ' + re.sub(r'[^a-z0-9& ]+', ' ', question.lower()) + ' '
    known = {n for names, _ in AREAS for n in names} | {n.lower() for n in cities.city_names()} | {c.lower() for c in cities.counties()} | set(CITY_NAMES)
    found = [o for o in OUTSIDE if (' ' + o + ' ') in q and not any(o in k or k in o for k in known if len(k) > 3)]
    for m in PLACE_RE.finditer(question):
        cand = m.group(1).strip(); words = [w.lower().strip('.,?') for w in cand.split()]
        if all(w in IGNORE for w in words): continue
        low = ' '.join(words)
        if any(k in low or low in k for k in known if len(k) > 3) or any(w in known for w in words): continue
        words = [w for w in words if w not in IGNORE]
        if words and ' '.join(words) not in found: found.append(' '.join(words))
    return [f.title() for f in found]

def parse(question, t0=None):
    t0 = t0 or today(); q = ' ' + question.lower().strip() + ' '
    area, matched = None, None
    for names, region in AREAS:
        hit = next((n for n in names if n in q), None)
        if hit: area, matched = region, hit; break
    target, how = parse_date(q, t0)
    named = cities.find_cities(question); county = cities.find_county(question)
    plural = bool(re.search(r'\b(cities|towns|city|which city)\b', q)) or any(w in q.split() for w in ('city', 'cities'))
    rank_intent = any(re.search(r'\b' + w + r'\b', q) for w in RANK_WORDS)
    wants_trend = any(w in q for w in TREND_WORDS) and not ('forecast' in q and not any(w in q for w in ('since', 'trend', 'over time', 'history')))
    wants_county = 'county' in q or (county is not None and not plural)
    city_named = None if (wants_county and not plural and 'county' in q) else (named[0] if named and not (plural and rank_intent) else None)
    return {'question': question.strip(), 'area': area, 'area_matched': matched, 'date': target, 'date_how': how,
            'wants_peak': any(re.search(r'\b' + w + r'\b', q) for w in PEAK_WORDS), 'county': county, 'category': cities.find_category(question), 'wants_trend': wants_trend,
            'city_level': plural or bool(city_named), 'ranking': plural and (rank_intent or not city_named), 'city_named': city_named,
            'unknown_places': unknown_places(question), 'forecast_words': any(w in q for w in FORECAST_WORDS), 'knowledge_style': question.lower().strip().startswith(KNOWLEDGE_STARTS)}


def starter_questions():
    v = cities.view('all'); top = v['cities'][0]['name']
    return ['What is the forecast peak demand tomorrow in the Bay Area?', 'Which Bay Area cities use the most electricity?', f'How much electricity does {top} use?', 'How has electricity use in Santa Clara County changed since 2010?', 'How accurate is the forecast?']

def route_rules(p):
    """Fallback router: keywords and parsed places/dates -> (tool name, arguments, notes)."""
    if p['knowledge_style'] and not p['area'] and not p['date'] and not p['wants_peak'] and not p['county'] and not p['city_named']: return 'search_notes', {'query': p['question']}, []
    if p['wants_trend'] and (p['county'] or not p['city_level']) and (p['county'] or p['area'] in (None, 'PGE-TAC')):
        return 'county_trend', {'county': p['county'] or 'Santa Clara'}, ([] if p['county'] else ['No county named, so I used Santa Clara.'])
    asked = bool(p['date'] or p['forecast_words'] and p['wants_peak'])
    if p['city_level'] and p['ranking'] or (p['city_level'] and not p['city_named']):
        return 'city_ranking', {'county': p['county'], 'category': p['category'], 'date': str(p['date']) if p['date'] else None, 'asked_forecast': asked}, []
    if p['city_named']: return 'city_profile', {'city': p['city_named'], 'date': str(p['date']) if p['date'] else None, 'asked_forecast': bool(p['date'] and p['forecast_words'])}, []
    return 'forecast_grid', {'area': p['area'] or 'CA ISO-TAC', 'date': str(p['date']) if p['date'] else None}, []

ROUTER_PROMPT = ('You route questions for an electricity demand assistant to exactly one tool. Today is {today} ({weekday}), Pacific time. Convert words like "today", "tomorrow" or weekday names to ISO dates. '
                 'There is no data for any single city on a given day, only past yearly use by city, so route "which city will use the most today" to city_ranking with asked_forecast=true. '
                 'Grid forecasts cover only California grid areas. Always call exactly one tool.')

class QState(TypedDict, total=False):
    question: str; t0: Any; p: dict; refuse: str; call: dict; routed_by: str; notes_lines: list; out: dict; path: list

def _cfg(config): return (config or {}).get('configurable', {})

def g_guard(s, config):
    p = parse(s['question'], s['t0']); known_any = bool(p['area'] or p['county'] or p['city_named'] or cities.find_cities(s['question']))
    if p['unknown_places'] and not known_any:
        names = ', '.join(p['unknown_places'])
        return {'p': p, 'path': ['guard'], 'refuse': (f'I do not have electricity data for {names}, so I did not run a forecast or show a number. I only cover California: the five grid areas (whole California ISO, PG&E, Southern California Edison, San Diego Gas & Electric, Los Angeles DWP) '
                                                       'and, for past use, 101 Bay Area cities and county totals. If you want a number for the nearest thing I cover, try one of the questions below.'), 'notes_lines': [f'Place: {names} (no data for it)']}
    return {'p': p, 'path': ['guard'], 'refuse': ''}

def after_guard(s): return 'refuse' if s['refuse'] else 'route'

def g_route(s, config):
    c = _cfg(config); t0 = s['t0']; model = c.get('model'); name = args = None; routed = 'rules'; note = []
    if model is not None:
        try:
            tools = build_tools(c['ctx']); msg = model.bind_tools(tools).invoke([SystemMessage(ROUTER_PROMPT.format(today=t0, weekday=f'{t0:%A}')), HumanMessage(s['question'])], config={'run_name': 'route-question', 'tags': ['router']})
            if msg.tool_calls: name, args, routed = msg.tool_calls[0]['name'], dict(msg.tool_calls[0]['args']), f'model ({model_name()}) via LangChain'
            else: note.append('The model did not pick a tool, so rules routed the question.')
        except Exception as e: note.append(f'Model unavailable ({type(e).__name__}: {str(e)[:160]}), so rules routed the question.')
    if name is None: name, args, extra = route_rules(s['p']); note += extra
    return {'call': {'name': name, 'args': args}, 'routed_by': routed, 'notes_lines': s.get('notes_lines', []) + note, 'path': s['path'] + ['route']}

def g_run(s, config):
    c = _cfg(config); tools = {t.name: t for t in build_tools(c['ctx'])}; call = s['call']; note = list(s['notes_lines']); routed = s['routed_by']
    try: res = tools[call['name']].invoke(call['args'])
    except Exception as e:
        if routed.startswith('model'):                       # the model's choice was invalid (bad county, date, ...): fall back to rules, never guess
            note.append(f'The model\'s tool choice was rejected ({type(e).__name__}: {str(e)[:120]}), so rules routed the question.'); routed = 'rules (after model choice was rejected)'
            name, args, extra = route_rules(s['p']); note += extra; call = {'name': name, 'args': args}; res = tools[name].invoke(args)
        else: raise
    return {'out': res, 'call': call, 'routed_by': routed, 'notes_lines': note, 'path': s['path'] + ['run_tool']}

def g_finish(s, config):
    c = _cfg(config); p = s['p']; memory = c['ctx']['memory']; notes = memory.search(s['question'], k=3)
    if s.get('refuse'):
        out = {'tool': 'out_of_scope', 'supported': False, 'answer': s['refuse'], 'suggestions': suggest('notes', {}), 'understood': s['notes_lines'] + ['Tool: none run']}
    else:
        out = dict(s['out']); tl = out.pop('tool_line', None); tool = out['tool']
        if tool in ('city_ranking', 'city_profile', 'county_trend'): u = [tl] + ([f'Day: {p["date"]} ({p["date_how"]})'] if p['date'] else [])
        else: u = [f'Area: {REGIONS[p["area"]] if p["area"] else "not stated, using the whole California ISO grid"}' + (f' (matched "{p["area_matched"]}")' if p['area_matched'] else ''),
                   f'Day: {p["date"]} ({p["date_how"]})' if p['date'] else 'Day: not stated', 'Measure: ' + ('highest (peak) demand' if p['wants_peak'] else 'demand forecast'), tl]
        out['understood'] = u + s['notes_lines'] + [f'Routed by: {s["routed_by"]}']
        if p['unknown_places']: out['answer'] = f'(I have no data for {", ".join(p["unknown_places"])}, so this covers only the place I recognized.) ' + out['answer']
    out.setdefault('result', None); out.setdefault('table', None); out.setdefault('view', None); out['notes'] = notes; out['engine'] = 'LangGraph: ' + ' > '.join(s['path'] + ['finish'])
    return {'out': out}

def build_graph():
    g = StateGraph(QState)
    g.add_node('guard', g_guard); g.add_node('route', g_route); g.add_node('run_tool', g_run); g.add_node('finish', g_finish); g.add_node('refuse', lambda s: {'path': s['path'] + ['refuse']})
    g.add_edge(START, 'guard'); g.add_conditional_edges('guard', after_guard, {'refuse': 'refuse', 'route': 'route'})
    g.add_edge('refuse', 'finish'); g.add_edge('route', 'run_tool'); g.add_edge('run_tool', 'finish'); g.add_edge('finish', END)
    return g.compile()

_GRAPH = None
def graph():
    global _GRAPH
    if _GRAPH is None: _GRAPH = build_graph()
    return _GRAPH

def answer(question, memory, forecast_fn, t0=None, model='auto'):
    """forecast_fn(region, target_date) -> result dict from agent.run_forecast. model: 'auto' (use a configured LangChain chat model if any), None (rules only), or a chat model."""
    t0 = t0 or today(); model = get_chat_model() if model == 'auto' else model
    ctx = {'memory': memory, 'forecast_fn': forecast_fn, 't0': t0}
    st = graph().invoke({'question': question, 't0': t0, 'path': []}, config={'run_name': 'demand-desk-ask', 'tags': ['ask'], 'metadata': {'question': question[:200]}, 'configurable': {'ctx': ctx, 'model': model}})
    return st['out']
