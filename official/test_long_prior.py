"""Two long-horizon proposals. Replay resets and all ratios independently."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from online_report import verify
from online_starts import propose,options
from search_trial import ONLINE,Trial
from slot_prior import LONG_PRIORS,reference
from test_online_starts import test as simulate,reject


def test():
    assert LONG_PRIORS=={'weaklong':(False,False,8),'celllong':(True,True,32)}
    rng=np.random.default_rng(3173)
    cells=torch.tensor(np.tile(np.arange(35),60))
    k=len(cells)
    seen=rng.integers(0,200,k)
    bad=rng.binomial(seen,.03)
    # Include slots that always fail as well as slots with no history.
    bad[0::7]=seen[0::7]
    h=torch.tensor(np.stack((seen*rng.integers(1,351,k),seen,bad),1),dtype=torch.double)
    for method in LONG_PRIORS:
        assert method in ONLINE and options(method)==(.5,900*32)
        for s,updates in [(966,128),(82,1000),(84,1000),(134,1000),(136,1000)]:
            trial=Trial(method,s,updates)
            assert trial.entropy==0 and trial.arm=='control'
            if s==966:
                assert trial.reference(Path('tmp'))==Path('tmp/checkA')
            else:
                assert trial.control.name=='ordinary'
        reject(lambda:Trial(method,966,36))
        reject(lambda:Trial(method,82,128))
        for x in [h,h*0,h*.0985]:
            q=propose(cells,x,method)
            np.testing.assert_allclose(q.numpy(),reference(cells.numpy(),x.numpy(),method),
                                       atol=1e-15,rtol=1e-12)
            if method=='celllong':
                torch.testing.assert_close(q,propose(cells,x,'cellvar'),rtol=0,atol=0)
        assert not torch.equal(propose(cells,h,method),propose(cells,h,'long'))
        a,c=simulate(method=method)
        rows=a['draw_summary']
        assert rows['boundaries']==[0,1950,3550]
        assert rows['half']==28800 and rows['mix']==.5 and rows['proposal']==method
        for key,x in [('half',9600),('mix',.75),('proposal','long')]:
            wrong=deepcopy(a)
            wrong['draw_summary'][key]=x
            reject(lambda:verify(0,wrong,c,len(a['first']),method=method))
        other='weaklong' if method=='celllong' else 'celllong'
        wrong=deepcopy(a)
        wrong['draw_summary']['proposal']=other
        reject(lambda:verify(0,wrong,c,len(a['first']),method=other))
    print('LONG_PRIOR_OK')


if __name__=='__main__':
    test()
