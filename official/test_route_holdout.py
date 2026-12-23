"""Check bank orientation, slot grouping, signed comparisons and the chosen endpoint."""
import numpy as np
from route_holdout import chosen,summarize,diagnose


def test_pairs():
    rng=np.random.default_rng(888)
    shape=(5,5,256)
    old=rng.integers(0,3,shape)
    new=rng.integers(0,3,shape)
    first=rng.random(shape)<.25
    slots=rng.integers(0,100,shape)
    episodes=lambda y:np.stack((y,np.where(y==2,375,27)))
    panel={'old':episodes(old),'new':episodes(new),'start':episodes(np.where(first,new,old)),
           'step':episodes(old.copy())}
    panel['step'][0,4,2,:]=0
    panel['step'][1,4,2,:]=37
    v=summarize(panel,slots,100)
    a=v['pairs']['step_minus_old']['outcomes']['clean']
    assert a['net']==int((old[4,2]!=0).sum())
    assert a['by_bank']==[0,0,0,0,a['net']] and a['by_task']==[0,0,a['net'],0,0]
    acts={'start':dict(initial_new=first,actions=panel['start'][1],new=panel['start'][1]*first,
                       switches=np.zeros(shape,dtype=int)),
          'step':dict(initial_new=first,actions=panel['step'][1],new=np.full(shape,4),
                      switches=np.where(first,2,1))}
    d=diagnose(panel,acts)
    assert d['start']['mismatched_length']==0 and not d['start']['vs_counterfactual']['losses']
    assert d['step']['vs_old']['multiple']['n']==first.sum()
    assert d['step']['vs_old']['one_old_to_new']['n']==(~first).sum()
    for arm in ('old','new','start','step'):
        for k in ('step','start'):
            if arm not in ('old','new',k):
                continue
            pooled={name:dict(level=v) for name,v in zip(('old','new','start','step'),(1.,-1.,.9,.8))}
            selection=dict(pooled=pooled,decision={k:pooled[arm]})
            assert chosen(selection,k)==arm


if __name__=='__main__':
    test_pairs()
    print('PASS paired routing results')
