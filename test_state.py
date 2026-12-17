import unittest
import numpy as np
import torch
from state_reset import distribution, StepRisk


class StateTest(unittest.TestCase):
    def test_constant(self):
        np.testing.assert_allclose(distribution(np.ones(8)),1/8)

    def test_draw_correction(self):
        s=np.array([0.,.01,.1,.5,1.])
        q=distribution(s)
        w=1/(len(q)*q)
        self.assertLessEqual(w.max(),5)
        np.testing.assert_allclose(q*w,1/len(q))
        self.assertAlmostEqual(np.dot(q,w*s),s.mean())
        self.assertAlmostEqual(1/np.dot(q,w*w),len(q)**2/np.sum(1/q))

    def test_no_action(self):
        model=StepRisk(1110)
        self.assertEqual(model(torch.ones(3,1110)).shape,(3,2))
        with self.assertRaises(RuntimeError):
            model(torch.ones(3,1118))
