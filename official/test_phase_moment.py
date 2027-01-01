"""python test_phase_moment.py in the same directory as clean_twenty and clean_four."""
import itertools
import unittest
import torch
from clean_twenty import allocate, schedule
from phase_moment import phase_moment

torch.set_num_threads(2)


def direct(g, n, idx):
    x = (g*(5/n.double())[:, None])[idx]
    m = torch.zeros_like(x[:, 0])
    for step in x.unbind(1):
        m = .9*m + .1*step
    p = x.cumsum(1)/torch.arange(1, 21)[None, :, None]
    return dict(prefix=p.var(0, unbiased=False).sum(-1),
                m20=m.var(0, unbiased=False).sum())


class TestMoment(unittest.TestCase):
    def test_no_uniform_dominance(self):
        g = torch.tensor([[7.,1.,7.,1.],[4.,5.,4.,5.]], dtype=torch.double)
        n = allocate(g.square())
        r = phase_moment(g[:,:,None]*g[:,None,:], n)
        self.assertGreater(r['phase']['m20'][0], r['shuffle']['m20'][0])
        self.assertGreater(r['phase']['m20'][1], r['repeat']['m20'][1])

    def test_exact(self):
        torch.manual_seed(123)
        g = torch.randn(4, 7, dtype=torch.double)
        n = torch.tensor([17, 1, 1, 1])
        # Enumerate all 20*19*18 distinct shuffles, including the rare rows.
        pos = torch.tensor(list(itertools.permutations(range(20), 3)))
        shuffled = torch.zeros(len(pos), 20, dtype=torch.long)
        shuffled.scatter_(1, pos, torch.arange(1, 4).expand_as(pos))
        repeated = torch.tensor(list(itertools.permutations(range(4)))).repeat(1, 5)
        phase = schedule(n.repeat(20, 1), torch.arange(20)[:, None])
        result = phase_moment((g@g.T)[None], n[None])
        for key, quota, idx in [('phase', n, phase), ('shuffle', n, shuffled),
                                ('repeat', torch.full_like(n, 5), repeated)]:
            for field, expected in direct(g, quota, idx).items():
                torch.testing.assert_close(result[key][field][0], expected, atol=1e-12, rtol=1e-11)

    def test_all_quotas(self):
        n = torch.tensor([[a,b-a,c-b,20-c] for a,b,c in itertools.combinations(range(1,20),3)])
        torch.manual_seed(7)
        g = torch.randn(len(n),4,6,dtype=torch.double)
        r = phase_moment(g@g.transpose(1,2), n)
        # Independent index construction using the published five residues.
        phase = torch.tensor([x+y for x in (0,2,4,1,3) for y in (0,10,5,15)])
        points = (phase + torch.arange(20)[:,None]) % 20
        idx = (points[None,:,:,None] >= n.cumsum(1)[:,None,None,:]).sum(-1)
        x = (g*(5/n.double())[:,:,None])[torch.arange(len(n))[:,None,None],idx]
        m = torch.zeros_like(x[:,:,0])
        for step in x.unbind(2):
            m = .9*m+.1*step
        p = x.cumsum(2)/torch.arange(1,21)[None,None,:,None]
        torch.testing.assert_close(r['phase']['prefix'], p.var(1,unbiased=False).sum(-1))
        torch.testing.assert_close(r['phase']['m20'], m.var(1,unbiased=False).sum(-1))
        for z in r.values():
            self.assertTrue((z['prefix'][:,-1] == 0).all())
        torch.testing.assert_close(r['phase']['prefix'][:,0], r['shuffle']['prefix'][:,0])

    def test_degenerate_and_batch(self):
        n = torch.full((5000,4),5)
        q = torch.ones(5000,4,4)
        q[0] = 0
        for z in phase_moment(q,n).values():
            self.assertLess(float(z['prefix'].abs().max()),1e-13)
            self.assertLess(float(z['m20'].abs().max()),1e-13)
        n[0,0] = 0
        with self.assertRaises(ValueError):
            phase_moment(q,n)


if __name__ == '__main__':

    g = torch.diag_embed(torch.tensor([[1.,1.,1.,1.],[10.,4.,3.,3.]],dtype=torch.double))
    q = g@g.transpose(1,2)
    n = allocate(q.diagonal(dim1=1,dim2=2))
    print('orthogonal example counts:',n.tolist())
    for name,z in phase_moment(q,n).items():
        print(name, 'm20', z['m20'].tolist(), 'prefix 4,8,12,16,20', z['prefix'][:,3::4].tolist())
    unittest.main()
