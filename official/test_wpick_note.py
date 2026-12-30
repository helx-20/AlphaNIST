"""Validate report accounting and both edges of the training gate."""
import copy
from pathlib import Path
import numpy as np
from wpick_note import check,evidence,N,AGES,CODES
from wpick_compare import analyze


def case(favor):
    slots=np.broadcast_to(np.arange(4096)%1501,(5,5,4096))
    slots=slots.copy()
    slots[0,:,:1502]=np.arange(1502)
    y=np.zeros(slots.shape+(6,),dtype=np.int8)
    y[...,0:256,::2]=1
    y[...,40:310,1::2]=2
    y[...,90:260,2:4]=0
    y[...,270:282,3]=1
    if not favor:
        y[...,4:6]=0
        y[...,:20,4:6]=2
    q=analyze(y,slots,200)
    assert q['slots']==37530 and q['draws']==200
    q['groups']=[list(x) for x in q['groups']]
    d={}
    for j,(m,a) in enumerate(q['groups']):
        k=[(y[...,j]==i).sum((0,2)).tolist() for i in range(3)]
        d[m,a]=dict(by_task=k[0],safety=k[1],timeout=k[2],success=sum(k[0]))
    return q,d


def test():
    for good in (True,False):
        valid,t=case(good)
        assert check(valid,t)==good
        for col in ('pp','se','joint','counts','groups','seed','ratio'):
            q=copy.deepcopy(valid)
            if col=='counts':
                q[col][0][0][1]-=1
            elif col=='groups':
                q[col][3][0]='P'
            elif col=='seed':
                q[col]+=1
            elif col=='ratio':
                q['end_failure_ratio']['W_P']=3
            elif col=='joint':
                q['items']['W_P_mean'][col][0]+=1
            else:
                q['items']['W_P_mean'][col]+=1
            try:
                check(q,t)
            except AssertionError:
                continue
            raise AssertionError(col)
    root=Path(__file__).resolve().parent
    if (root/'WpickGrowplainS80U36.json').is_file():
        evidence(root,36)
        print('W pilot receipt and retained controls passed')
    print('W gate and seven corruptions per direction passed')


if __name__=='__main__':
    test()
