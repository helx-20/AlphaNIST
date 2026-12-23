"""Small invariance tests for ranking and paired totals on five banks."""
import numpy as np
from five_development import plan,combine,summary
from five_banks import source


def test():
    assert plan(11)[0]==plan(55)[0]=='original'
    assert all(plan(w)[0]=='eight' for w in (9,10,12,13,14,15,16,17))
    assert source('official')==('balancedStableA',54000)
    assert source('fresh57')==('RefreshMeanS68U5000',57000)
    assert source('bandfirm')==('SearchBandfirmS66U1000',54000)
    names=['ordinary','method']
    tables=[]
    records=[]
    for b in range(5):
        x=np.zeros((5,4096),dtype=np.int8)
        x[b,:6]=1
        y=np.zeros_like(x)
        y[b,3:13]=1
        tables.append(dict(ordinary=x,method=y))
        records.append(dict(models={k:dict(sha=k,success=int(t.sum()),by_task=t.sum(1).tolist(),
                    safety=(4096-t.sum(1)).tolist(),timeout=[0]*5) for k,t in tables[-1].items()}))
    slots=np.tile(np.arange(4096)%16,(5,5,1))
    a=combine(tables,slots,names,names[0],names[1:])['method']
    assert a['wins']==35 and a['losses']==15 and a['net']==20
    assert a['by_task']==a['by_bank']==[4]*5
    assert a['macro']['pp']==20/1024
    b=summary(records,names)
    assert b['method']['success']==50 and b['ordinary']['success']==30
    records[3]['models']['method']['sha']='other'
    try:
        summary(records,names)
    except AssertionError:
        pass
    else:
        raise AssertionError('mixed checkpoints accepted')


if __name__=='__main__':
    test()
    print('FIVE_DEVELOPMENT_OK')
