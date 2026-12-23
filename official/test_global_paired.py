"""Sign, slot, interaction and identity checks for the 2 x 2 comparison."""
import numpy as np
from global_paired import analysis,ARMS,REFERENCES
from global_suite import key
from pool_publish import identity
from test_seed_selection import reject


def run():
    slots=np.tile((np.arange(18)//3)[None,None,:],(5,5,1))
    rng=np.random.default_rng(625713)
    panel={}
    for m in (*ARMS,*REFERENCES):
        y=rng.choice([0,1,2],size=slots.shape,p=[.84,.1,.06])
        t=np.where(y==2,375,rng.integers(60,150,size=slots.shape))
        panel[m]=y,t
    a=analysis(panel,slots,100)
    assert len(a['pairs'])==12 and a['interaction'] is not None
    for pair in a['pairs'].values():
        x=pair['candidate']
        y=pair['reference']
        assert x in ARMS and y!=x
        for k,d in pair['outcomes'].items():
            assert d['net']==d['won']-d['lost']==a['counts'][x][k]-a['counts'][y][k]
            assert pair['slots']['total']==5*5*6
    for i in (0,2):
        arms=ARMS[i:i+2]
        partial=analysis({k:panel[k] for k in (*REFERENCES,*arms)},slots,100)
        assert len(partial['pairs'])==5 and partial['interaction'] is None
        assert all(a['pairs'][p]==q for p,q in partial['pairs'].items())
    for k,m in zip(ARMS[2:],ARMS[:2],strict=True):
        panel[k]=panel[m]
    b=analysis(panel,slots,100)
    assert all(v['macro']['interval']==[0.,0.] for v in b['interaction'].values())
    assert key('poolplain',55000)=='poolplain55'
    assert identity('flowtree',58000)==('SearchFlowtreeS66U5000',5000,'tree')
    reject(lambda:key('poolplain',54200))
    reject(lambda:identity('ordinary',59000))
    del panel['adaptive54']
    reject(lambda:analysis(panel,slots,100))
    print('GLOBAL_PAIRED_OK')


if __name__=='__main__':
    run()
