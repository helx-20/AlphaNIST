"""Check crossed-policy signs, ordered substitutions and non-additivity on shared slots."""
from pathlib import Path
import sys

import numpy as np

from global_average import load_panel
from noise_cross import NATIVE,CROSS
from noise_effect import measure,SQUARES
from refresh_endpoint import compare


def test():
    ids=np.broadcast_to([0,0,1,2],(5,5,4))
    def row(ys):
        label=np.broadcast_to(ys,ids.shape)
        return np.stack([label,np.where(label==2,375,90)])
    both=row([0,0,0,0])
    mixed=row([0,1,0,2])
    neither=row([1,1,1,1])
    panel={m:mixed for m in (*NATIVE,*CROSS)}
    panel.update(w58=both,w59=both,sdw58s59=neither,sdw59s58=neither,sdoldsw=both)
    counts,z=measure(panel,ids,200)
    assert counts['w58']['clean']==counts['w59']['clean']==100
    assert z['selected']['native']['clean']['macro']['pp']==0
    assert z['selected']['interaction']['clean']['macro']==dict(pp=200.,interval=[200.,200.])
    assert z['selected']['scale_first']['clean']['net']==-100
    assert z['selected']['scale_second']['clean']['net']==100
    assert z['official']['scale_first']['clean']['won']==50
    assert z['official']['actor_second']['clean']['net']==0
    assert z['uniform']['interaction']['timeout']['macro']['interval']==[0.,0.]
    for name,(a,b,c,d) in SQUARES.items():
        for k,(x,y) in dict(native=(a,d),scale_first=(a,b),actor_second=(b,d),
                            actor_first=(a,c),scale_second=(c,d)).items():
            truth=compare(panel,ids,x,y,reps=200)['outcomes']
            assert truth==z[name][k]


def archived(root):
    # Only check paired arithmetic with prior real labels. These mocks are not crossed simulations.
    a,ia,_,_=load_panel(root,58000,'pool')
    b,ib,_,d=load_panel(root,59000,'pool')
    assert np.array_equal(ia,ib)
    p=dict(w58=a['flowplain'],w59=b['flowplain'],u58=a['poolplain'],u59=b['poolplain'],
           old=a['adaptive54'])
    for key,(m,_) in CROSS.items():
        p[key]=p[m]
    _,result=measure(p,ia,5000)
    truth=d['pairs']['flowplain_minus_poolplain']['outcomes']
    for f,x in truth.items():
        r=result['between']['native'][f]
        assert {k:v for k,v in r.items() if k!='coefficients'}=={k:v for k,v in x.items() if k!='coefficients'}
    for g in SQUARES:
        assert result[g]['scale_first']['clean']['net']==result[g]['interaction']['clean']['net']==0


if __name__=='__main__':
    test()
    if len(sys.argv)==2:
        archived(Path(sys.argv[1]))
    print('PASS paired scale, mean plus normalization and interaction terms')
