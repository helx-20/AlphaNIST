import unittest
import torch
from branch_fit import measure


class PoolTests(unittest.TestCase):
    def test_sign_ties_and_denominator(self):
        y=torch.tensor([[0,1]*4,[1]*8,[0]*8])
        p=torch.arange(3)
        for sign,expected in ((1,1.),(-1,0.),(0,.5)):
            a=measure(y,sign*y.float(),p)
            self.assertEqual(a["mixed"],1)
            self.assertEqual(a["mean_pool_auc"],expected)
            self.assertEqual(a["uniform"],.5)
            if sign:
                self.assertGreater(sign*a["delta"],0)

    def test_no_contrast(self):
        a=measure(torch.zeros(2,8),torch.randn(2,8),torch.tensor([4,4]))
        self.assertIsNone(a["mean_pool_auc"])
        self.assertEqual(a["delta"],0)


if __name__=="__main__":
    unittest.main()
