"""Check global task balance with actual reset and split code on synthetic paths."""
from copy import deepcopy
import numpy as np
import torch
from fixed_five import TASKS
from test_seed_selection import reject
from test_global_replay import sample
from global_traffic import traffic,table,mass


def report(tree):
    d,r,x=sample(tree)
    workers=[]
    q=d['draw_summary']
    for seed in (66,67):
        workers.append(dict(**deepcopy(r),seed=seed,draws=q['draws'],weighted_draws=q['weighted_draws']))
    y=np.array(r['by_task'])*2
    n,c,f,s=y.sum(0).tolist()
    total=dict(steps=n,completed=c,failed=f,safety=s,timeout=f-s,by_task=y.tolist(),
               draws=(np.array(q['draws'])*2).tolist(),weighted_by_task=(np.array(r['weighted_by_task'])*2).tolist(),
               unique_failed_starts=2*r['unique_failed_starts'])
    tag='tree' if tree else 'control'
    proof=dict(ranks=workers,total=total)
    out=traffic(tag,proof,n)
    assert sum(out['last_active'])==8192
    before=d['slots']['cells'].numpy()%5
    avg=[x[before==i].mean() for i in range(5)]
    bank=dict(counts=np.bincount(before),unique=len(x),size=len(x),overlap=0,
              file='abc',classifier='m',tasks=list(TASKS))
    ref=dict(size=len(x),mean_score=avg,bank='abc',model='m',q=q['q'],min_ratio=q['min_w'],max_ratio=q['max_w'])
    v=mass(bank,ref)
    bad=deepcopy(ref)
    bad['mean_score'][1]*=1.01
    reject(lambda:mass(bank,bad))
    if tree:
        assert out['extra_failures']>0
        b=deepcopy(proof)
        b['ranks'][0]['branches']['directions'][0][1]+=1
        reject(lambda:traffic(tag,b,n))
        b=deepcopy(proof)
        for t in b['ranks']:
            t['branches']['directions']=np.array(t['branches']['directions']).T.tolist()
        reject(lambda:traffic(tag,b,n))
    else:
        assert out['extra_failures']==0
    return out,v


if __name__=='__main__':
    torch.set_num_threads(1)
    left,x=report(False)
    right,y=report(True)
    assert x==y
    rows=table(dict(control=left,tree=right,law=x))
    assert 'RJ45' in rows and '净增位置' in rows
    print('GLOBAL_TRAFFIC_OK')
