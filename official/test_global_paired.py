"""Sign checks for the sole mixed-pool comparison and the three descriptive references."""
import numpy as np

from global_paired import analysis,ARMS,REFERENCES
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
    assert a['primary']=='pooltree_minus_poolplain' and len(a['pairs'])==7
    for pair in a['pairs'].values():
        x=pair['candidate']
        y=pair['reference']
        assert x in ARMS and (y in REFERENCES or y=='poolplain')
        for key,d in pair['outcomes'].items():
            assert d['net']==d['won']-d['lost']==a['counts'][x][key]-a['counts'][y][key]
    panel['pooltree']=panel['poolplain']
    exact=analysis(panel,slots,100)['pairs'][a['primary']]
    assert all(v['macro']['interval']==[0.,0.] for v in exact['outcomes'].values())
    del panel['rolling54']
    reject(lambda:analysis(panel,slots,100))
    print('GLOBAL_PAIRED_OK')


if __name__=='__main__':
    run()
