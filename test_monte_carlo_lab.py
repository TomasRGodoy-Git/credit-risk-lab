import unittest
import monte_carlo_lab as mc
from monte_carlo_lab import np


class SimulationTests(unittest.TestCase):
    def test_tail_direction(self):
        self.assertEqual(mc.tail(np.arange(200)),(197,198.5))

    def test_event_order(self):
        # Default first, early payment, default on tie, mature.
        codes = mc.event_codes(np.array([.1,.9,.6,.999]),np.full(4,.5),np.array([2,1,2,3]),3)
        np.testing.assert_array_equal(codes,[0,3,1,5])

    def test_extreme_hazards(self):
        np.testing.assert_array_equal(mc.event_codes(np.array([.1,.9]),np.array([0,1]),np.array([24,24]),24),[47,0])

    def test_payoffs(self):
        lookup = mc.payoff_table(mc.BASE)
        self.assertAlmostEqual(lookup[1,0],450)
        self.assertEqual(lookup[1,-1],0)
        t = mc.replace(mc.BASE,cpr=0)
        expected = mc.lab.total(mc.lab.schedule(mc.lab.survival([0],t),t),"pv")
        self.assertAlmostEqual(lookup[0,-1],expected)

    def test_identical_approval_masks(self):
        pd = np.array([.05,.2,.4])
        masks = np.ones((2,3),bool)
        a,e = mc.simulate(pd,masks,mc.SCENARIOS[1],2000,11)
        b,_ = mc.simulate(pd,masks,mc.SCENARIOS[1],2000,11)
        np.testing.assert_array_equal(a[:,0],a[:,1])
        np.testing.assert_array_equal(a,b)
        self.assertEqual(mc.paired(a,11)["delta_worst_npv"],0)

    def test_mean_independent_of_correlation(self):
        pd = np.array([.03,.12,.25])
        masks = np.ones((2,3),bool)
        _,a = mc.simulate(pd,masks,mc.SCENARIOS[0],2000,14)
        _,b = mc.simulate(pd,masks,mc.SCENARIOS[1],2000,14)
        np.testing.assert_array_equal(a,b)
