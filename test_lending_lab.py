import unittest
from dataclasses import replace
import lending_lab as lab


class LendingTests(unittest.TestCase):
    def setUp(self):
        self.t = lab.Contract()

    def test_amortization(self):
        t = replace(self.t,cpr=0,coupon=0)
        rows,_ = lab.evaluate([0],t)
        self.assertAlmostEqual(rows[1]["contract_payment"],1000/24)
        self.assertAlmostEqual(lab.total(rows,"scheduled_principal"),1000)
        self.assertAlmostEqual(rows[24]["contract_close"],0)

    def test_probability_partition(self):
        for p in (0,.12,.8,1):
            counts = lab.survival([p],self.t)
            self.assertAlmostEqual(counts[:12,1].sum(),p)
            self.assertAlmostEqual(counts[:,1:4].sum(),1)
            lab.np.testing.assert_allclose(counts[:,0],counts[:,1:].sum(axis=1))

    def test_full_default(self):
        rows,s = lab.evaluate([1],self.t)
        self.assertAlmostEqual(rows[7]["recovery"],550)
        self.assertAlmostEqual(rows[1]["debt_repaid"],800)
        self.assertAlmostEqual(s["loss"],450)
        self.assertIsNone(s["break_even"])

    def test_lag(self):
        _,a = lab.evaluate([.1],self.t)
        _,b = lab.evaluate([.1],replace(self.t,lag=12))
        self.assertAlmostEqual(a["profit"],b["profit"])
        self.assertGreater(a["npv"],b["npv"])

    def test_price(self):
        counts = lab.survival([.1,.2],self.t)
        price = lab.price(counts,self.t)
        rows = lab.schedule(counts,replace(self.t,coupon=price))
        self.assertAlmostEqual(lab.total(rows,"pv"),0,places=7)

    def test_prepay(self):
        rows,s = lab.evaluate([0],replace(self.t,cpr=1))
        self.assertEqual(s["prepaid"],1)
        self.assertAlmostEqual(rows[1]["scheduled_principal"]+rows[1]["early_principal"],1000)

    def test_no_discount(self):
        _,s = lab.evaluate([.1],replace(self.t,hurdle=0))
        self.assertAlmostEqual(s["profit"],s["npv"])

    def test_bad_pd(self):
        with self.assertRaises(ValueError):
            lab.hazards([1.1],.1)
