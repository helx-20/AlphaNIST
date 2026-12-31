"""Check the two-reference decision and equality boundaries without actual experiment data."""
import copy
import numpy as np
from piece_stats import compare,SEED,ARMS
import piece_stats
from matched_signal import inspect
from piece_note import gates,report,close


def verify():
    rng=np.random.default_rng(736)
    x=rng.normal(size=(96,3,4,23))*np.array([1,1,.4,.3])[None,None,:,None]+1.5
    s=rng.random((len(x),2,4))
    rows=[dict(self=v@v.transpose(0,2,1),other=v@(x.sum(0)-v).transpose(0,2,1),
               shuffle=t[0],order=t[1]) for v,t in zip(x,s,strict=True)]
    z=compare(rows)
    a=inspect(rows,piece_stats)
    assert a['tag']==118 and a['seed']==SEED
    a['gram']=z['source']='synth'
    assert gates(z,a)==['E','S']
    z['coverage']={k:dict(fail=124,weighted_fail=.01,mean_weight=1.3,min_inclusion=.125,std_vs_pool=1.) for k in ARMS}
    v=report(z,a)
    assert v.count(' 对 ')==24 and '值得进一步实训' in v
    for x in ['E','S']:
        for y in ['W','R']:
            r=copy.deepcopy(a)
            r['detail'][x+y+'_update']['gain']=False
            assert gates(z,r)==[k for k in 'ES' if k!=x]
            for tag in ['error','variance']:
                p=x+'_'+y+'_update'
                d=copy.deepcopy(z)
                d['items'][p+'_'+tag]['hi']=0.
                d['gate'][p].update(improves=False,halves=False)
                assert gates(d,a)==[k for k in 'ES' if k!=x]
    close(z,copy.deepcopy(z))
    print('projected and original decisions on 96 synthetic pools and 12 alternative gates passed')


if __name__=='__main__':
    verify()
