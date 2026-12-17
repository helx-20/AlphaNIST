import unittest
from unittest.mock import patch
import numpy as np
from assembly_policy.rl.risk import RiskSampler
from assembly_policy.rl.vecenv import LocalVecEnv, OBS_KEYS


class Pilot(unittest.TestCase):
    def sampler(self):
        return RiskSampler(np.arange(24).reshape(4, 6), np.zeros(4, int), np.arange(4), 7)

    def test_labels_resume_and_correction(self):
        s = self.sampler()
        s.update([0, 1] * 63, [True, False] * 63)
        s.refresh()
        self.assertEqual(s.fitted, 0)
        s.update([0, 1], [True, False])
        s.refresh()
        self.assertEqual(s.fitted, 128)
        np.testing.assert_array_equal(s.replay[:128, 1], [0, 1] * 64)
        self.assertGreater(s.q[1], s.q[0])
        self.assertGreaterEqual(s.q.min(), .2 / 4)
        np.testing.assert_allclose(s.q @ (np.arange(4) / (4*s.q)), 1.5)
        t = self.sampler()
        t.load_state_dict(s.state_dict())
        np.testing.assert_array_equal(t.sample(20), s.sample(20))

    def test_delayed_draw(self):
        # Same entry, three proposals. Termination swaps in the preloaded ratio.
        ratios = iter([.7, .8, 1.2])
        history = []
        def provider(k, *args):
            if args:
                history.append(args)
            return np.zeros(k, int), np.zeros((k, 1)), np.zeros(k, int)
        with patch("assembly_policy.rl.vecenv.BatchedAssemblyEnv") as sim:
            env = LocalVecEnv([], 1, None, provider, ratio=lambda e: np.array([next(ratios)]))
            sim.return_value.t = np.zeros(1)
            sim.return_value.observe.return_value = {k: np.zeros(1) for k in OBS_KEYS}
            for i in range(65):
                sim.return_value.step.return_value = (None, np.array([i == 64]), {"success": np.array([False])})
                self.assertEqual(env.iw[0], .7)
                self.assertFalse(history)
                env.step(None)
            self.assertEqual(len(history), 1)
            self.assertEqual(env.iw[0], .8)
            self.assertEqual(env.next_iw[0], 1.2)


if __name__ == "__main__":
    unittest.main()
