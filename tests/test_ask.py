import tempfile, unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch
from demand_agent import ask
from demand_agent.memory import Memory

T = date(2026, 12, 2)
class Ask(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(ask, 'get_chat_model', return_value=None); patcher.start(); self.addCleanup(patcher.stop)
        self.m = Memory(Path(tempfile.mkdtemp()) / 'm.db'); self.calls = []
        def fake(region, target):
            self.calls.append((region, target)); return {'summary': f'Forecast for {target}.', 'area_label': region}
        self.fn = fake

    def test_parse(self):
        p = ask.parse("What's the forecast of the highest electricity demand city today in Bay area?", T)
        self.assertEqual((p['area'], p['date'], p['wants_peak'], p['city_level']), ('PGE-TAC', T, True, True))
        self.assertEqual(ask.parse('peak demand tomorrow in San Diego', T)['area'], 'SDGE-TAC')
        self.assertEqual(ask.parse('forecast for Friday in southern california', T)['date'], date(2026, 12, 4))
        self.assertEqual(ask.parse('demand on 2026-12-05', T)['date'], date(2026, 12, 5))
        self.assertEqual(ask.parse('forecast dec 5', T)['date'], date(2026, 12, 5))
        self.assertTrue(ask.parse('What is a GWh?', T)['knowledge_style'])

    def test_city_forecast_question_gets_honest_lead_ranking_and_grid_forecast(self):
        r = ask.answer('What is the forecast of the highest electricity demand city today in the Bay Area?', self.m, self.fn, T)
        self.assertEqual(self.calls, [('PGE-TAC', T)]); self.assertFalse(r['supported']); self.assertEqual(r['tool'], 'city_ranking')
        self.assertIn('cannot forecast a city', r['answer']); self.assertTrue(r['table']['rows']); self.assertEqual(r['view']['date'], str(T))

    def test_city_ranking_without_date_runs_no_forecast(self):
        r = ask.answer('Which city uses the most electricity?', self.m, self.fn, T)
        self.assertEqual(self.calls, []); self.assertTrue(r['supported']); self.assertEqual(r['tool'], 'city_ranking'); self.assertIn('San Jose', r['answer'])
        r = ask.answer('Which cities in Marin County use the most commercial electricity?', self.m, self.fn, T); self.assertEqual(r['view']['area'], 'Marin'); self.assertEqual(r['view']['category'], 'Commercial')

    def test_city_profile_and_county_trend(self):
        r = ask.answer('How much electricity does Oakland use?', self.m, self.fn, T); self.assertEqual(r['tool'], 'city_profile'); self.assertEqual(self.calls, []); self.assertIn('not a forecast', r['answer'])
        r = ask.answer('How has electricity use in San Mateo County changed since 2010?', self.m, self.fn, T); self.assertEqual(r['tool'], 'county_trend'); self.assertIn('2025 and 2026 are not published', r['answer']); self.assertTrue(r['trend']['gwh'])

    def test_every_suggested_follow_up_is_answerable(self):
        qs = list(ask.starter_questions())
        for q in ['Which cities in Marin County use the most commercial electricity?', 'How much electricity does Oakland use?', 'How has electricity use in San Mateo County changed since 2010?', 'Peak demand tomorrow in San Diego']:
            qs += ask.answer(q, self.m, self.fn, T)['suggestions']
        self.assertGreater(len(qs), 8)
        for q in qs:
            r = ask.answer(q, self.m, self.fn, T); self.assertTrue(r['tool'] in ('forecast', 'city_ranking', 'city_profile', 'county_trend', 'notes'), q); self.assertTrue(r['supported'], q)

    def test_normal_forecast_question(self):
        r = ask.answer('Peak demand tomorrow in San Diego', self.m, self.fn, T)
        self.assertEqual(self.calls, [('SDGE-TAC', T + timedelta(days=1))]); self.assertTrue(r['result'])

    def test_out_of_window_and_knowledge(self):
        r = ask.answer('forecast jan 25 california', self.m, self.fn, T); self.assertEqual(self.calls, []); self.assertIn('30 days ahead', r['answer'])
        r = ask.answer('What is a GWh?', self.m, self.fn, T); self.assertIn('gigawatt', r['answer']); self.assertEqual(self.calls, [])
        r = ask.answer('how accurate is the forecast', self.m, self.fn, T); self.assertIn('baseline', r['answer'])
    def test_places_outside_coverage_are_refused_not_answered_with_california(self):
        for q in ['How much electricity does Seattle use today?', 'how much electricity does new york use today', 'Forecast tomorrow in Texas', 'How much electricity does Sacramento use?', 'Peak demand tomorrow in Portland Oregon', 'What is the forecast peak demand tomorrow in the Taiwan?']:
            r = ask.answer(q, self.m, self.fn, T); self.assertEqual(r['tool'], 'out_of_scope', q); self.assertFalse(r['supported']); self.assertIn('do not have electricity data', r['answer']); self.assertTrue(r['suggestions'])
        self.assertEqual(self.calls, [])

    def test_known_places_are_not_flagged_and_mixed_questions_are_noted(self):
        for q in ['forecast for Friday in Southern California', 'Peak demand tomorrow in San Diego', 'How has electricity use in San Mateo County changed since 2010?', 'How much electricity does San Jose use?', 'Forecast Dec 5 in the Bay Area', 'forecast on Thanksgiving in PG&E area', 'What is a GWh?']:
            self.assertEqual(ask.unknown_places(q), [], q)
        r = ask.answer('Compare Seattle and Oakland electricity use', self.m, self.fn, T); self.assertNotEqual(r['tool'], 'out_of_scope'); self.assertIn('no data for Seattle', r['answer'])
if __name__ == '__main__': unittest.main()

from tests.fake_llm import ScriptedChat
class AskWithModel(unittest.TestCase):
    def setUp(self):
        self.m = Memory(Path(tempfile.mkdtemp()) / 'm.db'); self.calls = []
        def fake(region, target): self.calls.append((region, target)); return {'summary': f'Forecast for {target}.', 'area_label': region}
        self.fn = fake
    def ask(self, q, script):
        model = ScriptedChat(script=script, seen=[]); return ask.answer(q, self.m, self.fn, T, model=model), model

    def test_model_picks_the_tool_and_arguments(self):
        r, model = self.ask('what will the grid look like on friday for san diego', [{'name': 'forecast_grid', 'args': {'area': 'SDGE-TAC', 'date': '2026-12-04'}}])
        self.assertEqual(self.calls, [('SDGE-TAC', date(2026, 12, 4))]); self.assertIn('model', ' '.join(r['understood'])); self.assertIn('LangGraph', r['engine']); self.assertIn('Today is 2026-12-02', model.seen[0][0])
        r, _ = self.ask('biggest users in Marin?', [{'name': 'city_ranking', 'args': {'county': 'Marin', 'category': 'commercial'}}])
        self.assertEqual(r['tool'], 'city_ranking'); self.assertEqual(r['view']['area'], 'Marin'); self.assertEqual(r['view']['category'], 'Commercial')

    def test_invalid_model_choice_falls_back_to_rules(self):
        r, _ = self.ask('Which cities in Marin County use the most electricity?', [{'name': 'city_ranking', 'args': {'county': 'Atlantis'}}])
        self.assertEqual(r['tool'], 'city_ranking'); self.assertEqual(r['view']['area'], 'Marin'); self.assertIn('rejected', ' '.join(r['understood']))
        r, _ = self.ask('forecast tomorrow', [{'name': 'forecast_grid', 'args': {'area': 'MARS-TAC'}}]); self.assertEqual(r['tool'], 'forecast')

    def test_model_error_or_no_tool_falls_back_to_rules(self):
        r, _ = self.ask('How much electricity does Oakland use?', [RuntimeError('api down')]); self.assertEqual(r['tool'], 'city_profile'); self.assertIn('unavailable', ' '.join(r['understood']))
        r, _ = self.ask('How much electricity does Oakland use?', [{'text': 'sure!'}]); self.assertEqual(r['tool'], 'city_profile')

    def test_places_we_have_no_data_for_are_refused_before_the_model_is_called(self):
        r, model = self.ask('How much electricity does Seattle use today?', [{'name': 'forecast_grid', 'args': {}}])
        self.assertEqual(r['tool'], 'out_of_scope'); self.assertEqual(model.seen, []); self.assertEqual(self.calls, []); self.assertIn('refuse', r['engine'])

    def test_model_cannot_make_up_a_city_forecast(self):
        r, _ = self.ask('forecast electricity for San Jose tomorrow', [{'name': 'city_profile', 'args': {'city': 'San Jose', 'date': '2026-12-03', 'asked_forecast': True}}])
        self.assertFalse(r['supported']); self.assertIn('cannot forecast', r['answer']); self.assertEqual(self.calls, [('PGE-TAC', date(2026, 12, 3))])

class TestDayWords(unittest.TestCase):
    def test_day_after_tomorrow(self):
        from datetime import date
        t0 = date(2026, 12, 5)
        for q, d in (('peak demand day after tomorrow in the Bay Area?', date(2026, 12, 7)), ('peak demand tomorrow', date(2026, 12, 6)), ('forecast in 3 days', date(2026, 12, 8)), ('the day before yesterday', date(2026, 12, 3))):
            self.assertEqual(ask.parse_date(' ' + q + ' ', t0)[0], d)

class TestFarDates(unittest.TestCase):
    def test_far_future_phrases_are_dates_outside_the_window(self):
        from datetime import date
        t0 = date(2026, 12, 5)
        for q, d in (('peak demand same day next year in the Bay Area?', date(2027, 12, 5)), ('forecast next month', date(2027, 1, 4)), ('forecast in 2 weeks', date(2026, 12, 19))):
            self.assertEqual(ask.parse_date(' ' + q + ' ', t0)[0], d)
    def test_next_year_question_is_declined_not_answered_for_tomorrow(self):
        m = Memory(Path(tempfile.mkdtemp()) / 'm.db'); calls = []
        with patch.object(ask, 'get_chat_model', return_value=None):
            r = ask.answer('What is the forecast peak demand same day next year in the Bay Area?', m, lambda region, target: calls.append((region, target)) or {'summary': 'x', 'area_label': region}, date(2026, 12, 5))
        self.assertEqual(calls, []); self.assertIn('too far ahead', r['answer']); self.assertIn('2027-12-05', r['answer'])

class TestPastDates(unittest.TestCase):
    def test_past_phrases(self):
        from datetime import date
        t0 = date(2026, 12, 5)
        for q, d in (('same day last year in the Bay Area', date(2025, 12, 5)), ('forecast 2 weeks ago', date(2026, 11, 21)), ('demand last month', date(2026, 11, 5)), ('3 days ago', date(2026, 12, 2))):
            self.assertEqual(ask.parse_date(' ' + q + ' ', t0)[0], d)
    def test_last_year_is_declined(self):
        m = Memory(Path(tempfile.mkdtemp()) / 'm.db'); calls = []
        with patch.object(ask, 'get_chat_model', return_value=None):
            r = ask.answer('What is the forecast peak demand same day last year in the Bay Area?', m, lambda region, target: calls.append((region, target)) or {'summary': 'x', 'area_label': region}, date(2026, 12, 5))
        self.assertEqual(calls, []); self.assertIn('in the past', r['answer']); self.assertIn('2025-12-05', r['answer'])
