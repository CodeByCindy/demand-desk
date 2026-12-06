"""The question tools, as LangChain tools. Each one does real work and returns a plain dict the dashboard can show.
A language model (or the rule router) only chooses a tool and its arguments; the tool computes the answer and writes the caveats."""
from datetime import date, timedelta
from typing import Optional
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field
from .data import REGIONS, today
from . import cities

def _gwh(v): return f'{v:,.0f} GWh'

def suggest(tool, ctx):
    """Follow-up questions the agent can actually answer, built from what it just found. Every one maps to a working tool."""
    top = ctx.get('top_city'); county = ctx.get('county') or 'San Mateo'; other = next((c for c in cities.counties() if c != ctx.get('county')), 'Alameda'); cat = ctx.get('category') or 'Single-Family'
    if tool == 'city_ranking': s = [f'How has electricity use in {county} County changed since 2010?', f'Which {other} County cities use the most {cat.lower()} electricity?', f'How much electricity does {top} use?' if top else 'Which cities use the most commercial electricity?', 'What is the forecast peak demand tomorrow in the Bay Area?']
    elif tool == 'city_profile': s = [f'Which Bay Area cities use the most {cat.lower()} electricity?', f'How has electricity use in {county} County changed since 2010?', 'What is the forecast peak demand tomorrow in the Bay Area?']
    elif tool == 'county_trend': s = [f'Which cities in {county} County use the most electricity?', 'Which Bay Area cities use the most electricity?', 'How has electricity use changed in Alameda County over the last 20 years?']
    elif tool == 'forecast': s = ['Which Bay Area cities use the most electricity?', 'How accurate is the forecast?', 'Why is temperature not used?']
    else: s = ['Which Bay Area cities use the most electricity?', 'What is the forecast peak demand tomorrow in the Bay Area?', 'How has electricity use in Santa Clara County changed since 2010?']
    return s[:4]

def _table(v, n=10):
    return {'columns': ['Rank', 'City', 'County', 'GWh', 'Share'], 'rows': [[x['rank'], x['name'], x['county'], round(x['gwh']), f'{x["share_pct"]}%'] for x in v['cities'] if x['rank']][:n]}

def _day(d):
    if d in (None, ''): return None
    try: return date.fromisoformat(str(d))
    except ValueError: raise ValueError(f'Date must look like 2026-12-05, got {d!r}')

def _bay_county(name):
    if not name: return None
    hit = next((c for c in cities.counties() if c.lower() == str(name).strip().lower().replace(' county', '')), None)
    if not hit: raise ValueError(f'{name} is not one of the nine Bay Area counties in the city data')
    return hit

def _category(name):
    if not name: return None
    hit = next((c for c in cities.categories() if c.lower().replace('-', ' ') == str(name).strip().lower().replace('-', ' ')), None)
    if not hit: raise ValueError(f'Unknown building category: {name}. Choose from {", ".join(cities.categories())}')
    return hit

def build_tools(ctx):
    """ctx: {'memory': Memory, 'forecast_fn': callable(region, date) -> result, 't0': date}"""
    t0 = ctx['t0']; window = lambda d: t0 - timedelta(days=28) <= d <= t0 + timedelta(days=30)

    class ForecastArgs(BaseModel):
        area: str = Field('CA ISO-TAC', description='Grid area code: "CA ISO-TAC" (whole California ISO), "PGE-TAC" (PG&E, covers the Bay Area), "SCE-TAC" (Southern California Edison), "SDGE-TAC" (San Diego), "LADWP" (city of Los Angeles)')
        date: Optional[str] = Field(None, description='ISO date YYYY-MM-DD, from 28 days ago (a replay checked against actual demand) through 30 days ahead. Omit for tomorrow.')
    def forecast_grid(area='CA ISO-TAC', date=None):
        if area not in REGIONS: raise ValueError(f'Unknown grid area {area}')
        target = _day(date) or t0 + timedelta(days=1)
        if not window(target):
            return {'tool': 'forecast', 'supported': False, 'answer': f'I can cover dates from 28 days ago (compared with what really happened) through 30 days ahead ({t0 - timedelta(days=28)} to {t0 + timedelta(days=30)}). {target} is ' + ('in the past' if target < t0 else 'too far ahead') + ', so I did not run a forecast.' + ('' if target < t0 else ''), 'suggestions': suggest('forecast', {}), 'tool_line': 'Tool: grid forecast (date outside window)'}
        res = ctx['forecast_fn'](area, target)
        return {'tool': 'forecast', 'supported': True, 'answer': res['summary'], 'result': res, 'suggestions': suggest('forecast', {}), 'tool_line': f'Tool: grid forecast ({REGIONS[area]}, {target})'}

    class RankArgs(BaseModel):
        county: Optional[str] = Field(None, description='One of: Alameda, Contra Costa, Marin, Napa, San Francisco, San Mateo, Santa Clara, Solano, Sonoma. Omit for the whole Bay Area.')
        category: Optional[str] = Field(None, description='Building category: Agricultural, Commercial, Industrial, Institutional, Multi-Family, Other, Single-Family. Omit if the user did not say.')
        date: Optional[str] = Field(None, description='ISO date if the user mentioned a day (today, tomorrow, a date), else omit.')
        asked_forecast: bool = Field(False, description='True if the user asked for a forecast or prediction (for example "highest demand city today", "tomorrow"), False for plain past-use questions.')
    def city_ranking(county=None, category=None, date=None, asked_forecast=False):
        county = _bay_county(county); cat = _category(category) or cities.default_category(); target = _day(date); v = cities.view(county or 'all', cat)
        top = [x for x in v['cities'] if x['rank']][:3]; stab = v['rank_stability']
        txt = (f'Among {v["area_label"]} cities that report {cat.lower()} electricity for {v["year"]}, the highest are ' + ', '.join(f'{x["name"]} ({_gwh(x["gwh"])})' for x in top) + f'. {v["published_n"]} of {v["total_n"]} cities have a figure; the rest are masked or incomplete and are left out. '
               'This covers PG&E-metered electricity only (city-run utilities such as Palo Alto are missing).')
        if stab and stab['spearman']: txt += f' The order has been very stable: its match with {stab["compared_with"]} is {stab["spearman"]:.3f} (1.0 means identical), so a typical day looks like this ranking.'
        out = {'tool': 'city_ranking', 'supported': True, 'table': _table(v), 'view': {'area': county or 'all', 'category': cat, 'year': v['year'], 'date': str(target) if target else None},
               'tool_line': f'Tool: city ranking ({v["area_label"]}, {cat}, {v["year"]}' + ('' if category else '; no category named, so I used the one with the most cities reporting') + ')',
               'suggestions': suggest('city_ranking', {'top_city': top[0]['name'] if top else None, 'county': county, 'category': cat})}
        if target or asked_forecast:
            out['supported'] = False
            lead = 'No public source reports electricity demand for a single city on a given day, so I cannot forecast a city. The closest I can give you is this ranking from past data'
            if target and window(target):
                res = ctx['forecast_fn']('PGE-TAC', target); out['result'] = res
                txt = lead + f', plus the forecast for the PG&E grid area on {target:%A %b %d}. ' + txt + ' Grid forecast: ' + res['summary'] + ' Open the City view to see the ranking scaled to that day (an estimate).'
            else: txt = lead + (f'. {target} is outside the 30-day forecast window, so no grid forecast was run. ' if target else '. ') + txt
        out['answer'] = txt; return out

    class ProfileArgs(BaseModel):
        city: str = Field(..., description='A Bay Area city name from the city data, for example "Oakland" or "San Jose"')
        date: Optional[str] = Field(None, description='ISO date if the user mentioned a day, else omit.')
        asked_forecast: bool = Field(False, description='True if the user asked for a forecast, prediction or "today/tomorrow" use of the city.')
    def city_profile(city, date=None, asked_forecast=False):
        name = next((n for n in cities.city_names() if n.lower() == str(city).strip().lower()), None)
        if not name: raise ValueError(f'{city} is not a city in the Bay Area city data')
        target = _day(date); c = cities.city_profile(name)
        out = {'tool': 'city_profile', 'supported': True, 'tool_line': f'Tool: city profile ({c["city"]}, {c["year"]})'}
        if not c['rows']:
            out['answer'] = f'{c["city"]} has no published figures for {c["year"]}: every category is masked or incomplete in the source data.'
        else:
            r0 = c['rows'][0]; out['answer'] = (f'In {c["year"]}, {c["city"]} ({c["county"]} County) used the most PG&E-metered electricity in {r0["category"].lower()} buildings: {_gwh(r0["gwh"])}, rank {r0["rank"]} of {r0["of"]} cities reporting. '
                                                f'{c["categories_hidden"]} of 7 categories are hidden for this city. Categories cannot be added into one total because some are masked. This is past data, not a forecast.')
            out['table'] = {'columns': ['Category', 'GWh', 'Rank'], 'rows': [[x['category'], round(x['gwh']), f'{x["rank"]} of {x["of"]}'] for x in c['rows']]}
        out['view'] = {'area': c['county'], 'category': c['rows'][0]['category'] if c['rows'] else cities.default_category(), 'year': c['year'], 'date': None}
        if target and asked_forecast:
            out['supported'] = False; lead = 'I cannot forecast a single city\'s demand for a day (no public source reports it). '
            if window(target):
                res = ctx['forecast_fn']('PGE-TAC', target); out['result'] = res; out['view']['date'] = str(target); lead += f'The closest I can give is the PG&E grid-area forecast: {res["summary"]} '
            out['answer'] = lead + 'Its past use: ' + out['answer']
        out['suggestions'] = suggest('city_profile', {'county': c['county'], 'category': c['rows'][0]['category'] if c['rows'] else None}); return out

    class TrendArgs(BaseModel):
        county: str = Field(..., description='A California county name, for example "San Mateo" or "Alameda"')
    def county_trend(county):
        t = cities.county_trend(county)
        ch = ', '.join(f'{t[k]:+.1f}% over {k[7:-5]} years' for k in ('change_5y_pct', 'change_10y_pct', 'change_20y_pct') if k in t)
        return {'tool': 'county_trend', 'supported': True, 'tool_line': f'Tool: county trend ({t["county"]} County)',
                'answer': (f'{t["county"]} County used {_gwh(t["latest_gwh"])} in {t["latest_year"]} (all utilities, California Energy Commission). Change: {ch}. Highest year: {t["peak_year"]} at {_gwh(t["peak_gwh"])}. '
                           'These are past annual totals; 2025 and 2026 are not published yet, so I cannot say what this year will be.'),
                'table': {'columns': ['Year', 'GWh'], 'rows': [[y, round(g)] for y, g in list(zip(t['years'], t['gwh']))[-10:]]}, 'trend': {'years': t['years'], 'gwh': t['gwh'], 'county': t['county']},
                'suggestions': suggest('county_trend', {'county': t['county']})}

    class NotesArgs(BaseModel):
        query: str = Field(..., description='The user question about how the forecast works, accuracy, units, data sources or limits')
    def search_notes(query):
        notes = ctx['memory'].search(query, k=3); best = notes[0] if notes and notes[0]['score'] >= 0.12 else None
        return {'tool': 'notes', 'supported': bool(best), 'tool_line': 'Tool: notes search (vector similarity)', 'suggestions': suggest('notes', {}),
                'answer': best['body'] if best else 'I do not have a note on that. I can forecast grid-area demand for the next 30 days, rank Bay Area cities by past electricity use, show county trends, and explain how the forecast works.'}

    mk = lambda fn, name, desc, schema: StructuredTool.from_function(func=fn, name=name, description=desc, args_schema=schema)
    return [mk(forecast_grid, 'forecast_grid', 'Forecast hourly electricity demand and the peak for a California grid area (not a city) for today through 30 days ahead.', ForecastArgs),
            mk(city_ranking, 'city_ranking', 'Rank Bay Area cities (or cities in one Bay Area county) by PAST electricity use for a building category. Use for "which city uses the most" questions, including when the user wrongly asks for a city forecast.', RankArgs),
            mk(city_profile, 'city_profile', 'Show one Bay Area city\'s PAST electricity use by building category and its rank.', ProfileArgs),
            mk(county_trend, 'county_trend', 'Show how a California county\'s annual electricity use changed over past years (1990-2024).', TrendArgs),
            mk(search_notes, 'search_notes', 'Answer questions about how the forecast works, its accuracy, units like GWh/MW, data sources, and limits, from the agent\'s notes.', NotesArgs)]
