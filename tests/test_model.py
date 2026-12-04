import unittest
from datetime import date, timedelta
from demand_agent import model
from tests.fakes import demand

START = date(2026, 9, 1)
def hist(n=56, noise=None, growth=0.0):
    out = {}
    for i in range(n):
        d = START + timedelta(days=i)
        out[d] = {h: demand(d, h, noise(d, h) if noise else 0, growth, START) for h in range(24)}
    return out

class ModelTests(unittest.TestCase):
    def test_holidays_and_kinds(self):
        self.assertIn(date(2026, 11, 26), model.holidays(2026))       # Thanksgiving
        self.assertIn(date(2026, 7, 3), model.holidays(2026))         # July 4 is a Saturday: observed Friday
        self.assertEqual(model.day_kind(date(2026, 11, 26)), 'holiday')
        self.assertEqual([model.day_kind(date(2026, 12, d)) for d in (7, 8, 13)], ['monday', 'tuesday', 'sunday'])
        pool = model.reference_pool(date(2026, 12, 25), [date(2026, 12, 6), date(2026, 11, 26), date(2026, 12, 9)])
        self.assertEqual(pool, [date(2026, 12, 6), date(2026, 11, 26)])   # Sunday + Thanksgiving, not a Wednesday

    def test_perfect_weekly_pattern_gives_zero_error(self):
        h = hist(); target = START + timedelta(days=56)
        f, why = model.predict(h, target)
        for hr in range(24): self.assertAlmostEqual(f[hr], demand(target, hr), places=3)
        self.assertEqual(len(why['reference_days']), 4)
        res, errors = model.rolling_backtest(h, 21)
        self.assertEqual(len(res), 21); self.assertLess(model.summarize(res)['mean_mape_pct'], 1e-6)

    def test_uses_only_earlier_days(self):
        h = hist(); target = START + timedelta(days=30)
        full, _ = model.predict(h, target); cut, _ = model.predict({d: v for d, v in h.items() if d < target}, target)
        self.assertEqual(full, cut)

    def test_not_enough_history(self):
        with self.assertRaises(model.NotEnoughHistory): model.predict(hist(1), START + timedelta(days=30))

    def test_band_reflects_actual_errors(self):
        h = hist(noise=lambda d, hr: 0.03 * (1 if (d.toordinal() + hr) % 2 else -1))
        res, errors = model.rolling_backtest(h, 21); lo, hi = model.band(errors)
        self.assertLess(lo, 1); self.assertGreater(hi, 1); self.assertLess(hi - lo, 0.2)
        self.assertEqual(model.summarize([]), None)

    def test_quantile(self): self.assertEqual(model.quantile([1, 2, 3, 4, 5], .5), 3)
if __name__ == '__main__': unittest.main()
