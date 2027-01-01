"""Run python test_clean_fit.py alongside clean_fit.py. Synthetic CPU data only."""
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
import clean_fit as c


class TestFit(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(12)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.paths = [Path(tmp.name)/s for s in ('old.pt','r0.pt','r1.pt','out.pt','report.json')]
        net = c.Risk()
        net.mu.fill_(.2)
        net.sd.fill_(.8)
        torch.save(dict(model=net.state_dict()), self.paths[0])
        task = torch.repeat_interleave(torch.arange(5), torch.tensor([25,30,35,40,45]))
        self.n = len(task)
        slot = torch.arange(self.n).repeat(4)*7
        task = task.repeat(4)
        y = torch.zeros_like(slot)
        self.m = torch.stack((slot, y+8, y+2, y, y, task), 1).int()
        self.x = torch.randn(len(slot), 2, 294)
        self.x[:, 0] = self.x[:self.n, 0].repeat(4, 1)
        self.perm = torch.randperm(len(slot))
        self.save()

    def save(self):
        for rank in range(2):
            i = self.perm[rank::2]
            torch.save(dict(rank=rank, repeat=4, seed=3+rank, actor='a', screen='s', bank='b',
                            collector='c', engine='e', steps=50, x=self.x[i], meta=self.m[i]),
                       self.paths[rank+1])

    def test_groups(self):
        groups = c.split(self.m, self.n)
        shuffled = c.split(self.m[self.perm], self.n)
        seen = set()
        for k, i in groups.items():
            ids = set(self.m[i, 0].tolist())
            self.assertEqual(ids, set(self.m[self.perm[shuffled[k]], 0].tolist()))
            self.assertFalse(ids & seen)
            seen |= ids
            self.assertEqual(len(i), 4*len(ids))
            t = self.m[i, 5].long()
            for j in range(5):
                self.assertAlmostEqual(float(c.weights(t)[t == j].sum()), .2)
        self.assertEqual(len(seen), self.n)
        self.assertEqual(c.stats(self.m[groups['held']])['task_slots'], [5,6,7,8,9])

    def test_invalid(self):
        for col, val in [(0,7), (0,-1), (1,2), (2,-1), (3,3), (4,2), (5,1)]:
            m = self.m.clone()
            m[0,col] = val
            with self.assertRaises(ValueError):
                c.split(m, self.n)
        with self.assertRaises(ValueError):
            c.split(self.m[4:], self.n)
        d = c.load(self.paths[2])
        d['screen'] = 'wrong'
        torch.save(d, self.paths[2])
        with self.assertRaisesRegex(ValueError, 'screen'):
            c.read(self.paths[1:3])
        self.x[0,0,0] = float('nan')
        self.save()
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            c.read(self.paths[1:3])

    def test_metrics(self):
        t = self.m[:,5].long()
        y = (t == 0).long()*2
        z = torch.zeros(len(t), 3)
        r = c.metrics(z, y, t)
        self.assertAlmostEqual(r['log_loss'], math.log(3))
        self.assertAlmostEqual(r['failure_brier'], (.2+4*.8)/9)
        self.assertAlmostEqual(r['top_rate'], .2)
        self.assertAlmostEqual(r['coverage'], .01)
        self.assertIsNone(r['tasks'][1]['coverage'])
        y.zero_()
        y[0] = 1
        z[0,1] = 5
        self.assertAlmostEqual(c.metrics(z,y,t)['coverage'], 1.)
        z[1,1] = 5
        self.assertAlmostEqual(c.metrics(z,y,t)['coverage'], .5)
        self.assertIsNone(c.metrics(z,y*0,t)['coverage'])

    def test_cli_and_held_isolation(self):
        old, r0, r1, result, report = self.paths
        argv = ['clean_fit.py', *map(str,self.paths), '--epochs','2','--threads','1',
                '--expected-slots',str(self.n)]
        with patch.object(sys,'argv',argv):
            c.main()
        a = c.load(result)
        s = json.loads(report.read_text())
        self.assertEqual(s, a['summary'])
        self.assertEqual(s['best_epoch'], 2)
        for k, v in c.load(old)['model'].items():
            self.assertEqual(torch.equal(v, a['model'][k]), k in ('mu','sd'))
        i = c.split(self.m,self.n)['held']
        self.m[i,3] = 2
        self.x[i] = 100
        self.save()
        b = c.fit(old,[r0,r1],2,self.n)['summary']
        for key in ('validation_ce','current','best_epoch'):
            self.assertEqual(s[key], b[key])
        self.assertNotEqual(s['after'], b['after'])
        self.m[c.split(self.m,self.n)['validation'],3] = 2
        self.save()
        b = c.fit(old,[r0,r1],2,self.n)['summary']
        self.assertEqual(b['best_epoch'],0)
        self.assertEqual(b['previous'], b['current'])


if __name__ == '__main__':
    unittest.main()
