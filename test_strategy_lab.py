import unittest
import strategy_lab as s
from strategy_lab import np


class StrategyTests(unittest.TestCase):
    def test_break_even(self):
        t = s.Terms()
        self.assertAlmostEqual(s.value(s.break_even(t),t),0)
        self.assertLess(s.value(1,t),0)

    def test_no_discount(self):
        t = s.Terms(discount=0)
        self.assertAlmostEqual(s.value(0,t),110)
        self.assertAlmostEqual(s.value(1,t),-460)

    def test_recovery_delay(self):
        self.assertLess(s.value(.1,s.Terms(recovery_month=30)),s.value(.1,s.Terms()))

    def test_el(self):
        r = s.stats(np.array([.1,.2]),np.array([0,1]),s.Terms())
        self.assertAlmostEqual(r["expected_loss"],135)
        self.assertAlmostEqual(r["actual_loss"],450)

    def test_migration(self):
        a,b = np.array([1,1,0,0],bool),np.array([1,0,1,0],bool)
        groups = s.segments(a,b)
        np.testing.assert_array_equal(sum(groups.values()),np.ones(4))
        self.assertTrue(groups["Swap-in"][2])
        self.assertTrue(groups["Swap-out"][1])

    def test_optimize_and_ties(self):
        cutoff,_ = s.optimize(np.array([.05,.10]),np.array([0,1]),s.Terms())
        self.assertAlmostEqual(cutoff,.05)
