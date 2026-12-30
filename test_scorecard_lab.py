import unittest
import scorecard_lab as s
from scorecard_lab import np


class ScorecardTests(unittest.TestCase):
    def test_evidence_sign_smoothing(self):
        w,iv = s.evidence([9,0],[0,9])
        self.assertAlmostEqual(w[0],np.log(19))
        self.assertAlmostEqual(w[1],-w[0])
        self.assertTrue((iv>=0).all())

    def test_stability(self):
        x = np.arange(10)
        self.assertEqual(s.stability(x,x,[5]),0)
        self.assertAlmostEqual(s.stability(x,x+5,[5]),5/11*np.log(21))

    def test_points_scale(self):
        for score,odds in [(600,20),(620,40),(580,10)]:
            self.assertAlmostEqual(s.expit((s.OFFSET-score)/s.FACTOR),1/(1+odds))

    def test_boundary(self):
        bins = [dict(cuts=np.array([1]),woe=np.array([2,-1]))]
        np.testing.assert_array_equal(s.design(np.array([[0],[1],[2]]),bins).ravel(),[2,-1,-1])
        with self.assertRaises(ValueError):
            s.design(np.array([[np.nan]]),bins)

    def test_monotonicity(self):
        _,x,y,_ = s.lab.simulate(500)
        bins,_ = s.fit(x,y)
        for b,d in zip(bins,s.DIRECTION):
            n = b["bad"]+b["good"]
            self.assertEqual(n.sum(),len(y))
            self.assertTrue((d*np.diff(b["bad"]/n)>=0).all())
            self.assertTrue((d*np.diff(b["woe"])<=0).all())

    def test_constant(self):
        self.assertEqual(len(s.cuts_for(np.ones(100),np.arange(100)%2,1)),0)
