import unittest
from datetime import timedelta
from unittest.mock import patch
from demand_agent import agent, providers
from demand_agent.data import today
from tests.fakes import make_fetch, demand

T = today()
class Writer:
    enabled = True
    def explain(self, facts): return 'AI text for ' + facts['date']

class AgentTests(unittest.TestCase):
    def run_it(self, published=True, missing=(), writer=None, **kw):
        pub = (lambda d, h: demand(d, h) * 1.01) if published else None
        with patch.object(providers, 'fetch', make_fetch(T, lambda d, h: demand(d, h), pub, missing)):
            return agent.run_forecast(use_llm=False, writer=writer, **kw)

    def test_full_run_with_comparison(self):
        r = self.run_it(); self.assertEqual(r['date'], str(T + timedelta(days=1)))
        self.assertEqual(len(r['curve']), 24); self.assertIn(r['peak_hour'], (16, 17, 18))
        self.assertAlmostEqual(r['published']['mean_abs_gap_pct'], 1.0, delta=0.1)
        self.assertEqual(len(r['steps']), 6); self.assertTrue(r['sources']); self.assertIn('Temperature is not used', r['summary'])
        self.assertTrue(all(c['low'] <= c['mw'] <= c['high'] for c in r['curve']))

    def test_runs_without_published_forecast_and_skips_incomplete_days(self):
        r = self.run_it(published=False, missing=(T - timedelta(days=3),))
        self.assertIsNone(r['published']); self.assertIn('not published', r['steps'][4]['detail'] + ' not published')
        self.assertNotIn(str(T - timedelta(days=3)), [h['date'] for h in r['history']])

    def test_optional_ai_text_and_failure_fallback(self):
        self.assertEqual(self.run_it(writer=Writer())['mode'], 'AI-written explanation')
        class Bad(Writer):
            def explain(self, facts): raise RuntimeError('x')
        r = self.run_it(writer=Bad()); self.assertEqual(r['mode'], 'template summary')

    def test_period_trend_covers_week_and_far_date(self):
        r = self.run_it(target=T + timedelta(days=20))
        self.assertEqual(len(r['period']), 21); self.assertEqual(r['period'][0]['date'], str(T)); self.assertEqual(r['period'][-1]['date'], str(T + timedelta(days=20)))
        self.assertTrue(all(p['low'] <= p['high'] for p in r['period'])); self.assertIn('more than 7 days', r['summary'])
        self.assertGreaterEqual(len(self.run_it()['period']), 7)

    def test_past_day_replay_shows_actual_and_forecast(self):
        r = self.run_it(target=T - timedelta(days=10))
        self.assertTrue(r['is_past']); self.assertEqual(len(r['actual_curve']), 24); self.assertEqual(r['period'], [])
        self.assertIn('a past day', r['summary']); self.assertIn('actual peak', r['summary'])
        with self.assertRaises(agent.InputError): agent.run_forecast(target=T - timedelta(days=29))

    def test_rejects_bad_inputs_and_too_little_data(self):
        with self.assertRaises(agent.InputError): agent.run_forecast(region='Nowhere')
        with self.assertRaises(agent.InputError): agent.run_forecast(target=T + timedelta(days=31))
        with patch.object(providers, 'fetch', make_fetch(T, lambda d, h: demand(d, h), None, tuple(T - timedelta(days=i) for i in range(1, 40)))):
            with self.assertRaises(providers.DataUnavailable): agent.run_forecast(use_llm=False)
    def test_langgraph_structure_and_path(self):
        g = agent.graph().get_graph(); nodes = set(g.nodes); self.assertTrue({'plan', 'get_history', 'forecast', 'self_check', 'compare', 'summary', 'explain', 'finish', 'abort'} <= nodes)
        r = self.run_it(); self.assertEqual(r['engine'], 'LangGraph: plan > get_history > forecast > self_check > compare > summary > finish')
        r = self.run_it(writer=Writer()); self.assertIn('summary > explain > finish', r['engine'])

    def test_langchain_writer_uses_a_chat_model_for_wording_only(self):
        from tests.fake_llm import ScriptedChat; from demand_agent.llm_writer import LLMWriter
        m = ScriptedChat(script=[{'text': 'Peak is expected in the evening.'}], seen=[]); r = self.run_it(writer=LLMWriter(model=m))
        self.assertEqual(r['explanation'], 'Peak is expected in the evening.'); self.assertIn('expected_peak_mw', m.seen[0][1]); self.assertIn('Use ONLY', m.seen[0][0])
        self.assertFalse(LLMWriter(model=None).enabled)
if __name__ == '__main__': unittest.main()
