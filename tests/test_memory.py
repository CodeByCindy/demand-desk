import tempfile, unittest
from datetime import timedelta
from pathlib import Path
from demand_agent.data import today
from demand_agent.memory import Memory, TfidfEmbedder, cosine
from tests.fakes import demand, day_rows

def mem(): return Memory(Path(tempfile.mkdtemp()) / 'm.db')
def result(d, region='PGE-TAC', peak=None):
    peak = peak or max(demand(d, h) for h in range(24))
    return {'area': region, 'date': str(d), 'peak_mw': peak, 'peak_hour': 17, 'peak_range_mw': [peak * .98, peak * 1.02], 'published': {'published_peak_mw': peak * 1.01},
            'curve': [{'hour': h, 'mw': demand(d, h), 'low': 0, 'high': 0} for h in range(24)], 'model': {'kind': 'x'}}

class MemoryTests(unittest.TestCase):
    def test_vector_search_ranks_relevant_note_first(self):
        m = mem()
        for q, key in [('why is temperature not used', 'method-weather'), ('how accurate is the forecast', 'accuracy'), ('what is a GWh', 'glossary'), ('what does CAISO publish', 'data-caiso')]:
            self.assertEqual(m.search(q, k=1)[0]['key'], key, q)
        self.assertEqual(m.search('zzzz qqqq', k=3), [])          # nothing similar: no forced match

    def test_cosine_of_identical_text_is_one(self):
        e = TfidfEmbedder(); e.fit(['peak demand', 'weather']); v = e.embed(['peak demand'])[0]
        self.assertAlmostEqual(cosine(v, v), 1.0)

    def test_log_pending_resolve_and_lesson(self):
        m = mem(); d = today() - timedelta(days=2)
        m.log_forecast(result(d)); m.log_forecast(result(today() + timedelta(days=1)))
        self.assertEqual(len(m.pending()), 1)                      # only the past day can be checked
        def actuals(first, last, region):
            from demand_agent.providers import intervals, DataUnavailable
            rows = day_rows(d, 'ACTUAL', lambda dd, h: demand(dd, h) * 1.05, region)
            dicts = [dict(zip(['OPR_DT', 'MARKET_RUN_ID', 'TAC_AREA_NAME', 'INTERVALSTARTTIME_GMT', 'INTERVALENDTIME_GMT', 'MW'], r)) for r in rows]
            return {d: intervals(dicts, region, d, 'ACTUAL')}, [], []
        self.assertEqual(m.resolve_pending(actuals), 1)
        row = [x for x in m.log() if x['target_date'] == str(d)][0]
        self.assertAlmostEqual(row['hourly_error_pct'], 5 / 1.05, places=1); self.assertLess(row['peak_error_pct'], 0)
        self.assertEqual(len(m.pending()), 0)
        lesson = m.search(f'PG&E area forecast error {d}', k=1)
        self.assertEqual(m.db.execute("SELECT COUNT(*) FROM notes WHERE kind='lesson from a past forecast'").fetchone()[0], 1)
        self.assertEqual(m.resolve_pending(actuals), 0)            # not resolved twice
        m.log_forecast(result(d)); m.resolve_pending(actuals)       # the same day forecast again: one lesson, not two
        self.assertEqual(m.db.execute("SELECT COUNT(*) FROM notes WHERE kind='lesson from a past forecast'").fetchone()[0], 1)

    def test_unreachable_actuals_leave_forecast_waiting(self):
        m = mem(); m.log_forecast(result(today() - timedelta(days=2)))
        def boom(*a): raise RuntimeError('offline')
        self.assertEqual(m.resolve_pending(boom), 0); self.assertEqual(len(m.pending()), 1)
if __name__ == '__main__': unittest.main()
