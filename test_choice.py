import unittest
from unittest.mock import patch
import torch
from action_choice import exponential, probabilities, segment_weights, ActionChoice


class Check(unittest.TestCase):
    def test_exact(self):
        score=torch.tensor([[0.,.1,.2,.8],[0.,0.,0.,0.]])
        q=probabilities(score)
        self.assertTrue((q>=.05).all())
        torch.testing.assert_close(q.sum(1),torch.ones(2))
        f=torch.tensor([[3.,-1.,7.,9.],[-4.,8.,0.,1.]])
        torch.testing.assert_close((q*f/(4*q)).sum(1),f.mean(1))

    def test_sharp(self):
        raw=torch.tensor([[0.,.5,.8,1.],[.3]*4])
        q=exponential(raw)
        torch.testing.assert_close(q.sum(1),torch.ones(2))
        torch.testing.assert_close(q[1],torch.full((4,),.25))
        self.assertTrue((q>=.05).all() and q[0,-1]>.84)
        torch.testing.assert_close((q*raw/(4*q)).sum(1),raw.mean(1))

    def test_trace(self):
        raw=torch.tensor([[1.,2.],[.5,2.],[1.,1.],[1.,.3]])
        done=torch.tensor([[0,0],[1,1],[0,0],[0,0]])
        torch.testing.assert_close(segment_weights(raw,done),torch.tensor([[.5,2.],[.5,2.],[1.,.3],[1.,.3]]))

    def test_once_and_reset(self):
        class Mock:
            def score(self,x):
                return x[:,:,-1].sigmoid()
        with patch("action_choice.load_net",return_value=(Mock(),0.)):
            c=ActionChoice(2,"cpu")
        dist=torch.distributions.Normal(torch.zeros(2,8),torch.ones(2,8))
        choose=lambda:c.choose(dist,torch.zeros(2,960),torch.zeros(2,150))[1]
        self.assertTrue((choose()==1).all())
        w=choose()
        self.assertEqual(c.total,2)
        torch.testing.assert_close(choose(),w)
        c.finish([True,False])
        self.assertEqual(float(choose()[0]),1.)
        w2=choose()
        self.assertEqual(c.total,3)
        self.assertEqual(float(w[1]),float(w2[1]))


if __name__=="__main__":
    unittest.main()
