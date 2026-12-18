import unittest
import numpy as np
from split_sim import resample


class TestSplit(unittest.TestCase):
    def test_expected_mass_per_parent(self):
        risk=np.array([[.95,.01,.1,.3]])
        w=np.array([[2.,.25,.75,1.]])
        first=np.ones_like(w,dtype=bool)
        expected=np.zeros(4)
        for coin,prob in [(0.,.25),(.5,.75)]:
            idx,after,used=resample(risk,w,first,np.array([[0.,coin]]))
            self.assertTrue(used[0])
            self.assertEqual(after.sum(),4)
            expected+=prob*np.bincount(idx,weights=after.ravel(),minlength=4)
        np.testing.assert_allclose(expected,w[0])

    def test_first_mass(self):
        rng=np.random.default_rng(921)
        w=np.ones((8,16))
        for _ in range(400):
            first=rng.random(w.shape)>.5
            idx,new,_=resample(rng.random(w.shape),w,first,rng.random((8,2)))
            np.testing.assert_array_equal(idx//16,np.arange(128)//16)
            np.testing.assert_allclose((w*first).sum(1),(new*first.ravel()[idx].reshape(w.shape)).sum(1))
            self.assertTrue(new.min()>=.25 and new.max()<=2)
            np.testing.assert_allclose(new.sum(1),16)
            w=new

    def test_mid_only(self):
        risk=np.array([[1.,0.,.85,.2,.1]])
        w=np.ones_like(risk)
        for mask,want in [([0,0,0,0,0],False),([0,0,1,1,0],False),([0,0,1,1,1],True)]:
            ok=np.array([mask],bool)
            idx,new,used=resample(risk,w,w>0,np.zeros((1,2)),ok)
            self.assertEqual(bool(used[0]),want)
            self.assertTrue((idx[~ok[0]]==np.arange(5)[~ok[0]]).all())
            self.assertTrue((new[~ok]==1).all())
            self.assertEqual((idx==2).sum(),1+int(want))

    def test_no_contrast(self):
        w=np.ones((3,16))
        idx,new,used=resample(w,w,w>0,np.zeros((3,2)))
        np.testing.assert_array_equal(idx,np.arange(48))
        self.assertFalse(used.any())


if __name__=="__main__":
    unittest.main()
