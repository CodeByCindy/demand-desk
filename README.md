# Demand Desk: California electricity forecast agent

Capstone project for the Emeritus *Agentic AI Program*. An AI agent that forecasts electricity demand for five California grid areas (from public CAISO data) and shows past electricity use for 101 Bay Area cities. Built with **LangGraph**, **LangChain** and **LangSmith**.

![Forecast tab](docs/screenshots/forecast_full.png)

## Architecture

![Architecture](docs/architecture.png)

Two LangGraph graphs: a question graph (guard > route > run tool > finish) and a forecast graph (plan > get past demand > forecast > check itself > compare with CAISO > summary). The language model only chooses the tool; tools compute every number.

**Honest limits.** No public source reports electricity demand by city for a day, so the City view shows *past* data and any city number for a future day is a labeled estimate. The forecast model does not use temperature. See "Honest limits" and "Measured accuracy" below. Screenshots in `docs/screenshots/` were taken from real saved CAISO data (December 2, 2026), with no AI key set (template text).

## Quick start (Mac, Python 3.10+)

    cp .env.example .env        # then add your own API keys (optional: works without them)
    ./Start-Demand-Desk-Simple.command     # or: python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && python dashboard.py
    # open http://127.0.0.1:8790/

With no API key the agent still works (simple rules route questions, a template writes the summary). `.env` is git-ignored: never commit keys.

## Measured accuracy

Rolling 21-day test on real CAISO OASIS data saved on 2026-12-02 (each day forecast using only earlier days), average miss per hour:

| Area | Our model | Same day last week | Days model closer |
|---|---|---|---|
| California ISO (whole grid) | 3.96% | 4.91% | 14 of 21 |
| PG&E | 6.96% | 8.32% | 14 of 21 |
| Southern California Edison | 4.70% | 5.61% | 17 of 21 |
| San Diego Gas & Electric | 8.43% | 9.09% | 12 of 21 |
| LA Water and Power | 4.81% | 5.44% | 11 of 21 |

The gain is modest. Peak *hour* was found within 1 hour on only 29% of days for the whole grid (100% for PG&E). The test covers about three autumn/winter weeks only. Raw numbers: `docs/evidence/accuracy-2026-12-02.json`. Re-measure with `python scripts/evidence.py --as-of YYYY-MM-DD --out evidence/new.json` (downloads CAISO data) or add `--cache-dir cache` to reuse saved responses.

## Data and credits
- CAISO OASIS (public): hourly demand and forecasts by area, `oasis.caiso.com`.
- UCLA / BayREN Bay Area Energy Atlas, PG&E-metered city electricity 2015-2021, CC BY 4.0.
- California Energy Commission county electricity tables, 1990-2024.
- County outlines from the `click_that_hood` GeoJSON (Census origin; no licence is stated in that repository, so confirm terms before reuse). The grid-area map (`data/ca-areas.json`) is the author's approximation from county lines, not an official boundary.
- No personal data. No API keys in this repository.

## What it does (the forecast agent's six steps, shown on the page)
1. **Plan**: area + date to forecast.
2. **Get past demand** (tool): about 8 weeks of actual hourly demand from CAISO OASIS, with source URL, retrieval time and SHA-256.
3. **Forecast** (our model, `demand_agent/model.py`): same hour on the same weekday over the last 4 weeks (newest weighted most; holidays matched with Sundays/holidays). No trend term: on real CAISO data it made the forecast worse, so it was removed.
4. **Check itself**: re-runs the method on each of the last 21 days using only earlier data, and scores it against "same day last week". The shaded band is built from those errors (about 80% of hours).
5. **Compare** with CAISO's own published forecast for that date, if published.
6. **Summary**: a template, or a short explanation written by the language model (Claude or OpenAI) if a key is set. The model only explains numbers already computed; it never makes the forecast.

## Honest limits
- Temperature is not used. Training on weather needs years of past temperatures, which CAISO and the National Weather Service do not provide in bulk. A next step is to add a historical weather source and test whether it lowers the error.
- CAISO's own forecast may be more accurate. The page shows the measured gap and the method's recent error; it claims nothing beyond that.
- If CAISO is unavailable or a day is incomplete, the day is skipped or the run stops. Nothing is estimated or filled in.

## Tests (offline; use constructed data, no network)
    python -m unittest discover -s tests -t .

## Memory, vectors and questions
- **Forecast log** (`memory/memory.db`, SQLite): every forecast is saved as issued. When its day has passed, the agent fetches the actual demand, records the real error, and writes itself a short lesson note. Exact numbers, no vectors.
- **Text memory with vector search**: project notes (`demand_agent/knowledge.py`) and the lesson notes are searched by similarity. By default this uses a free local TF-IDF vector index: it matches shared words, not true meaning. If `OPENAI_API_KEY` is set it uses OpenAI embeddings (`text-embedding-3-small`) and the search becomes semantic. The page shows each note's similarity score.
- **Ask a question** (`demand_agent/ask.py`): free text such as "What is the forecast of the highest electricity demand today in the Bay Area?". The agent works out the area and day, searches its notes, runs the forecast when it can, and says plainly when it cannot. Example: no public source reports demand by city, so a "highest city" question gets the PG&E-area forecast plus an explanation, never an invented city ranking.
- Area names map to CAISO reporting areas (Bay Area to PG&E, San Diego to SDG&E, and so on). Forecasts cover today through 30 days ahead.


## City view and city/county tools

**What it is.** A second tab, "City view", shows Bay Area cities as a map (circle area = electricity use) and a ranking, for an area (whole Bay Area or one county), building category and year. It also appears as tools the question box can call.

**Data (past only).** `data/city-consumption.json`: UCLA/BayREN Bay Area Energy Atlas, PG&E-metered, 2015-2021, CC BY 4.0. `data/cec-consumption.json`: California Energy Commission county tables, 1990-2024. Masked or incomplete city figures are shown as "no figure", never zero, and are left out of ranks and subtotals. There is no all-category total, so one category is shown at a time.

**Scaled to forecast date (estimate).** Runs the PG&E-area grid forecast, takes CAISO's published forecast average for that day divided by the average of recent actual days, and multiplies every city's average daily use by it. It changes the size of the numbers, never the order, and is labelled an estimate. Without a CAISO published forecast for the day it is not offered.

**Question tools.** Router order: knowledge note, county trend (CEC), city ranking, city profile, grid forecast. A question about forecasting a city is answered with "no public source reports city demand for a day", then the closest valid answer (ranking plus the grid forecast). After each answer the agent suggests follow-up questions; a test checks that every suggestion maps to a working tool.

**Endpoints.** `GET /api/city-config`, `POST /api/city-view {area, category, year, date?}`.


## LangChain, LangGraph and LangSmith

**Where each is used.**
- **LangGraph** runs both agents as graphs. The forecast agent (`agent.py`): plan > get_history > forecast > self_check > compare > summary > (explain) > finish, with two conditional edges: stop if there is too little history, and call a language model only if one is configured. The question agent (`ask.py`): guard > route > run_tool > finish, where the guard refuses places there is no data for before any model is called.
- **LangChain** supplies the chat model (Anthropic or OpenAI), the five tools (`qtools.py`: `forecast_grid`, `city_ranking`, `city_profile`, `county_trend`, `search_notes`) and the prompt | model | parser chain that words the forecast explanation.
- **LangSmith** records every run as a trace (each graph node, each model call, each tool call) when tracing is on. Open https://smith.langchain.com, project `demand-desk`.

**What the language model does and does not do.** It picks which tool answers a question and fills in the arguments (county, category, date), and it can explain numbers that were already computed. It never produces a forecast or a figure. Tools compute answers and write the caveats. If the model's choice is invalid (unknown county, bad date) or the call fails, simple rules route the question instead, and the answer says so. With no API key everything still works: rules route, a template writes the summary.

**Setup.** Copy `.env.example` to `.env` and fill in `ANTHROPIC_API_KEY` (or `OPENAI_API_KEY`), plus `LANGSMITH_API_KEY`. `.env` is in `.gitignore`: never commit it. Start with `Start-Demand-Desk-Simple.command`, which installs the packages into `.venv` (needs Python 3.10+). The terminal prints which model and tracing state are active, and the page header shows the same.

**Tests** use a scripted fake chat model (`tests/fake_llm.py`), so they need no keys and make no API calls.
