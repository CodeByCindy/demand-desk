import unittest
from demand_agent import cities

class Cities(unittest.TestCase):
    def test_areas_and_defaults(self):
        a = cities.areas(); self.assertEqual(a[0]['key'], 'all'); self.assertEqual(sum(x['n'] for x in a[1:]), a[0]['n'])
        self.assertIn(cities.default_category(), cities.categories())

    def test_view_ranks_only_published_and_never_zero_fills(self):
        v = cities.view('all', 'Commercial', 2021)
        pub = [x for x in v['cities'] if x['rank']]; self.assertEqual(len(pub), v['published_n']); self.assertLess(v['published_n'], v['total_n'])
        self.assertTrue(all(x['gwh'] is None and x['status'] in ('masked', 'unavailable') for x in v['cities'] if not x['rank']))
        self.assertEqual([x['rank'] for x in pub], list(range(1, len(pub) + 1))); self.assertTrue(all(pub[i]['gwh'] >= pub[i + 1]['gwh'] for i in range(len(pub) - 1)))
        self.assertAlmostEqual(sum(x['share_pct'] for x in pub), 100, delta=1); self.assertAlmostEqual(v['subtotal_gwh'], sum(x['gwh'] for x in pub), places=1)

    def test_county_filter_and_scaled_estimate(self):
        v = cities.view('Marin', 'Single-Family', 2021, ratio=1.1); self.assertTrue(all(x['county'] == 'Marin' for x in v['cities']))
        for x in v['cities']:
            if x['gwh'] is None: self.assertIsNone(x['est_gwh_on_date'])
            else: self.assertAlmostEqual(x['est_gwh_on_date'], x['gwh_per_day'] * 1.1, places=3)
        self.assertIsNone(cities.view('Marin', 'Single-Family', 2021)['cities'][0]['est_gwh_on_date'])

    def test_scaling_never_changes_order(self):
        a = [x['name'] for x in cities.view('all', 'Single-Family', 2021, ratio=0.9)['cities']]; b = [x['name'] for x in cities.view('all', 'Single-Family', 2021, ratio=1.2)['cities']]
        self.assertEqual(a, b)

    def test_bad_input_and_stability(self):
        for bad in (dict(area='Nowhere'), dict(category='Nope'), dict(year=1999)):
            with self.assertRaises(ValueError): cities.view(**{'area': 'all', **bad})
        s = cities.view('all', 'Single-Family', 2021)['rank_stability']; self.assertGreater(s['spearman'], 0.95)
        self.assertEqual(cities.spearman([1, 2, 3, 4, 5], [10, 20, 30, 40, 50]), 1.0); self.assertEqual(cities.spearman([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]), -1.0)

    def test_profile_trend_and_finders(self):
        p = cities.city_profile('Oakland'); self.assertTrue(p['rows']); self.assertEqual(p['categories_hidden'], 7 - len(p['rows']))
        t = cities.county_trend('san mateo'); self.assertEqual(t['latest_year'], 2024); self.assertIn('change_10y_pct', t)
        self.assertEqual(cities.find_cities('does palo alto beat san jose'), ['Palo Alto', 'San Jose']); self.assertEqual(cities.find_county('in santa clara county'), 'Santa Clara')
        self.assertEqual(cities.find_category('commercial'), 'Commercial'); self.assertEqual(cities.find_category('homes'), 'Single-Family')
    def test_every_city_sits_inside_its_county_outline(self):
        o = cities.outlines()['counties']
        for c in cities._load()['city']['cities']:
            xs = [q[0] for r in o[c['county']] for q in r]; ys = [q[1] for r in o[c['county']] for q in r]
            self.assertTrue(min(xs) - .03 <= c['lon'] <= max(xs) + .03 and min(ys) - .03 <= c['lat'] <= max(ys) + .03, c['name'])
if __name__ == '__main__': unittest.main()
