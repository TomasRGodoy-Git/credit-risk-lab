import unittest
import credit_lab as lab

np = lab.np


class CreditTests(unittest.TestCase):
    def test_reproducible(self):
        a = lab.simulate(100)
        for x,y in zip(a,lab.simulate(100)):
            np.testing.assert_array_equal(x,y)
        self.assertEqual(a[1].shape,(500,6))
        self.assertTrue(((a[3]>0)&(a[3]<1)).all())

    def test_additive_explanation(self):
        base,phi = lab.shapley(lambda x: x[:,0]*2+x[:,1],np.array([3,5,9]),np.array([[1,2,1],[1,4,0]]))
        self.assertAlmostEqual(base,5)
        np.testing.assert_allclose(phi,[4,2,0])

    def test_perfect_ranking(self):
        scores = lab.evaluate(np.array([0,1]),np.array([.1,.9]))
        np.testing.assert_allclose(scores[:4],[1,1,1,.01])

    def test_policy(self):
        row = list(lab.policy(np.array([0,1]),np.array([.05,.2])))[0]
        self.assertEqual(row[1],1)
        self.assertAlmostEqual(row[-1],.03)

    def test_bootstrap(self):
        p = np.array([.4,.2,.3])
        self.assertEqual(lab.paired_interval(np.array([0,1,1]),p,p),(0,0,0))

    def test_test_labels_do_not_change_training(self):
        year,x,y,_ = lab.simulate(300)
        rates = lab.fit_models(year,x,y)
        y[year==4] = 1-y[year==4]
        again = lab.fit_models(year,x,y)
        for key in rates:
            np.testing.assert_allclose(rates[key](x),again[key](x))
