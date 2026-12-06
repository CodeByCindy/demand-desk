"""The agent's memory, in one SQLite file (memory/memory.db):
  1. a FORECAST LOG: every forecast as issued, later filled in with what actually happened (exact numbers, no vectors);
  2. a TEXT MEMORY: project notes and lessons learned from past forecasts, searchable by meaning with vectors.
Vectors: by default a small local bag-of-words embedding (no download, no key; it matches shared words, not true meaning).
With OPENAI_API_KEY set, OpenAI embeddings are used instead and search becomes semantic."""
import hashlib, json, math, os, re, sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from .data import REGIONS, today
from .knowledge import DOCS
from . import model

DB = Path(__file__).resolve().parent.parent / 'memory' / 'memory.db'
STOP = set('a an and are as at be by for from how in is it of on or that the this to was what when where which who why will with do does can i me my you your'.split())

class TfidfEmbedder:
    """Local, free, no download. Words are weighted by how rare they are across the notes (TF-IDF) and compared by cosine similarity.
    It matches shared words, not true meaning; the vectors are rebuilt from the stored notes at search time."""
    name = 'local-tfidf'; fitted = False
    def tokens(self, text):
        words = [w[:6] for w in re.findall(r'[a-z0-9&]+', text.lower()) if w not in STOP]   # crude prefix stemming: accurate / accuracy match
        return words + [a + '_' + b for a, b in zip(words, words[1:])]
    def fit(self, texts):
        df = {}
        for t in texts:
            for tok in set(self.tokens(t)): df[tok] = df.get(tok, 0) + 1
        n = len(texts); self.idf = {tok: math.log((1 + n) / (1 + c)) + 1 for tok, c in df.items()}; self.fitted = True
    def embed(self, texts):
        out = []
        for t in texts:
            v = {}
            for tok in self.tokens(t):
                if tok in self.idf: v[tok] = v.get(tok, 0) + self.idf[tok]
            n = math.sqrt(sum(x * x for x in v.values())) or 1.0; out.append({k: x / n for k, x in v.items()})
        return out

class OpenAIEmbedder:
    name = 'openai-text-embedding-3-small'
    def __init__(self): from openai import OpenAI; self.client = OpenAI(api_key=os.environ['OPENAI_API_KEY'], base_url=os.getenv('OPENAI_BASE_URL'))
    def embed(self, texts):
        r = self.client.embeddings.create(model='text-embedding-3-small', input=texts)
        return [d.embedding for d in r.data]

def default_embedder():
    if os.getenv('OPENAI_API_KEY'):
        try: return OpenAIEmbedder()
        except Exception: pass
    return TfidfEmbedder()
def cosine(a, b):
    if isinstance(a, dict): return sum(x * b.get(k, 0.0) for k, x in a.items())
    return sum(x * y for x, y in zip(a, b)) / ((math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))) or 1.0)

class Memory:
    def __init__(self, path=DB, embedder=None):
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True); self.embedder = embedder or default_embedder()
        self.db = sqlite3.connect(self.path, check_same_thread=False); self.db.row_factory = sqlite3.Row
        self.db.executescript('''CREATE TABLE IF NOT EXISTS forecasts(id INTEGER PRIMARY KEY, created_at TEXT, region TEXT, target_date TEXT, peak_mw REAL, peak_hour INTEGER, range_low REAL, range_high REAL,
            curve_json TEXT, published_peak_mw REAL, model_json TEXT, actual_peak_mw REAL, actual_peak_hour INTEGER, hourly_error_pct REAL, peak_error_pct REAL, resolved_at TEXT);
          CREATE TABLE IF NOT EXISTS notes(id INTEGER PRIMARY KEY, key TEXT UNIQUE, kind TEXT, title TEXT, body TEXT, created_at TEXT);
          CREATE TABLE IF NOT EXISTS vectors(note_id INTEGER, embedder TEXT, vec TEXT, PRIMARY KEY(note_id, embedder));''')
        for key, title, body in DOCS: self.add_note(key, 'project note', title, body)
    # ---- text memory ----
    def add_note(self, key, kind, title, body):
        self.db.execute('INSERT INTO notes(key,kind,title,body,created_at) VALUES(?,?,?,?,?) ON CONFLICT(key) DO UPDATE SET kind=excluded.kind,title=excluded.title,body=excluded.body',
                        (key, kind, title, body, datetime.now(timezone.utc).isoformat(timespec='seconds')))
        self.db.execute('DELETE FROM vectors WHERE note_id=(SELECT id FROM notes WHERE key=?)', (key,)); self.db.commit()
    def _ensure_vectors(self):
        rows = self.db.execute('SELECT id,title,body FROM notes WHERE id NOT IN (SELECT note_id FROM vectors WHERE embedder=?)', (self.embedder.name,)).fetchall()
        if rows:
            vecs = self.embedder.embed([r['title'] + '. ' + r['body'] for r in rows])
            self.db.executemany('INSERT OR REPLACE INTO vectors VALUES(?,?,?)', [(r['id'], self.embedder.name, json.dumps(v)) for r, v in zip(rows, vecs)]); self.db.commit()
    def search(self, query, k=3, min_score=0.05):
        try: return self._search(query, k, min_score)
        except Exception:
            if isinstance(self.embedder, TfidfEmbedder): raise
            self.embedder = TfidfEmbedder()          # embedding service failed (bad key, no credit, offline): fall back to local TF-IDF search
            return self._search(query, k, min_score)
    def _search(self, query, k=3, min_score=0.05):
        notes = self.db.execute('SELECT key,kind,title,body FROM notes').fetchall()
        texts = [r['title'] + '. ' + r['title'] + '. ' + r['body'] for r in notes]          # title counted twice
        if isinstance(self.embedder, TfidfEmbedder):
            self.embedder.fit(texts); vecs = self.embedder.embed(texts)
        else:                                                                                # stored vectors (OpenAI): embed only what is new
            self._ensure_vectors(); vmap = {r['note_id']: json.loads(r['vec']) for r in self.db.execute('SELECT note_id,vec FROM vectors WHERE embedder=?', (self.embedder.name,))}
            ids = {r['key']: r['id'] for r in self.db.execute('SELECT id,key FROM notes')}; vecs = [vmap[ids[r['key']]] for r in notes]
        q = self.embedder.embed([query])[0]
        hits = sorted(({'key': r['key'], 'kind': r['kind'], 'title': r['title'], 'body': r['body'], 'score': round(cosine(q, v), 3)} for r, v in zip(notes, vecs)), key=lambda h: -h['score'])
        return [h for h in hits[:k] if h['score'] >= min_score]
    # ---- forecast log ----
    def log_forecast(self, r):
        pub = r.get('published'); lo, hi = r['peak_range_mw']
        self.db.execute('INSERT INTO forecasts(created_at,region,target_date,peak_mw,peak_hour,range_low,range_high,curve_json,published_peak_mw,model_json) VALUES(?,?,?,?,?,?,?,?,?,?)',
                        (datetime.now(timezone.utc).isoformat(timespec='seconds'), r['area'], r['date'], r['peak_mw'], r['peak_hour'], lo, hi, json.dumps(r['curve']), pub['published_peak_mw'] if pub else None, json.dumps(r['model'])))
        self.db.commit()
    def log(self, limit=30): return [dict(x) for x in self.db.execute('SELECT id,created_at,region,target_date,peak_mw,peak_hour,range_low,range_high,published_peak_mw,actual_peak_mw,actual_peak_hour,hourly_error_pct,peak_error_pct,resolved_at FROM forecasts ORDER BY id DESC LIMIT ?', (limit,))]
    def pending(self): return [dict(x) for x in self.db.execute('SELECT * FROM forecasts WHERE resolved_at IS NULL AND target_date < ? ORDER BY target_date', (str(today()),))]
    def resolve_pending(self, load_actuals):
        """Fill in what actually happened. load_actuals(first, last, region) -> ({date: points}, sources, skipped). Returns number resolved."""
        done = 0
        for region in {p['region'] for p in self.pending()}:
            rows = [p for p in self.pending() if p['region'] == region]
            first = datetime.fromisoformat(rows[0]['target_date']).date(); last = datetime.fromisoformat(rows[-1]['target_date']).date()
            try: days, _, _ = load_actuals(first, last, region)
            except Exception: continue
            for p in rows:
                d = datetime.fromisoformat(p['target_date']).date()
                if d not in days: continue
                actual = model.as_hours(days[d]); fc = {c['hour']: c['mw'] for c in json.loads(p['curve_json'])}; hrs = [h for h in fc if h in actual and actual[h] > 0]
                if len(hrs) < 20: continue
                ape = sum(abs(actual[h] - fc[h]) / actual[h] * 100 for h in hrs) / len(hrs); ah = max(actual, key=actual.get); perr = (p['peak_mw'] - actual[ah]) / actual[ah] * 100
                self.db.execute('UPDATE forecasts SET actual_peak_mw=?,actual_peak_hour=?,hourly_error_pct=?,peak_error_pct=?,resolved_at=? WHERE id=?', (round(actual[ah], 1), ah, round(ape, 3), round(perr, 3), datetime.now(timezone.utc).isoformat(timespec='seconds'), p['id']))
                kind = model.day_kind(d); pub = f' CAISO\'s published forecast peaked at {round(p["published_peak_mw"]):,} MW.' if p['published_peak_mw'] else ''
                self.add_note(f'lesson-{region}-{d}', 'lesson from a past forecast', f'{REGIONS.get(region, region)} on {d} ({kind})',
                              f'On {d}, a {kind} in the {REGIONS.get(region, region)}, the forecast peak was {round(p["peak_mw"]):,} MW but the actual peak was {round(actual[ah]):,} MW (error {perr:+.1f} percent); average hourly error {ape:.1f} percent.{pub}' +
                              (' Holiday: demand behaves like a weekend.' if kind == 'holiday' else ''))
                done += 1
        self.db.commit(); return done
