"""Check slot cutoffs, tied onsets, inverse-proposal weighting and 350-step censoring."""
import numpy as np
import torch

from global_transfer import top,counts,metrics,labels


def run():
    p=np.array([.08,.02,.5,.25,.15])
    q=np.array([.26,.25,.25,.20,.04])
    s=np.array([.9,.2,.1,.4,.9])
    np.testing.assert_allclose(top(s,p,.10),[1,0,0,0,2/15])
    # At time 0, rank 0 lane 1 wins over rank 1 lane 0 and later releases.
    raw=[[[1,0],[0,2],[3,3],[2,1],[6,4],[9,0],[10,1]],
         [[0,0],[1,1],[2,1],[3,3],[6,0],[9,0],[10,2]]]
    parts=[]
    for rank,items in enumerate(raw):
        d=dict(ticks=353,mode='control',draw_summary={'resets':torch.tensor(items)})
        # Leftmost origins on each lane end one step later.
        bad=1 if not rank else 0
        bill=dict(n=2,ticks=353,rows=torch.tensor([[bad,bad,0,int(not rank),1.,1.,1.]],dtype=torch.float64))
        parts.append(labels(d,bill,rank,2))
    all_rows,first,info=counts(parts,p,q)
    assert info==dict(complete=10,failed=2,first=5,first_failed=1,unseen_mass=0.)
    np.testing.assert_allclose(first[:,1],[.08,0,0,0,0])
    np.testing.assert_allclose(all_rows[0],[p[0]/q[0]]*3)
    assert abs(metrics(first,s,p)['top']['0.01']['coverage']-.125)<1.e-12
    assert abs(metrics(first,s,p)['top']['0.1']['coverage']-1)<1.e-12
    # Dropping the final reset of lane zero would censor an allegedly complete start.
    d['draw_summary']['resets']=torch.tensor(raw[-1][:-1])
    try:
        labels(d,bill,1,2)
    except AssertionError:
        pass
    else:
        raise AssertionError('lost horizon not caught')
    print('OK first-per-slot vs per-episode, ties and horizon cutoff')


if __name__=='__main__':
    run()
