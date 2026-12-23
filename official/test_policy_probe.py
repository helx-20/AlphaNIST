"""Frozen probes preserve every non-target bit and use equal weights on actors."""
import torch
from policy_probe import YEARS,ARMS,RECIPES,COUNT,DEV,MEAN,VAR,STD,label,parameters,identical


def reject(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError('invalid probe accepted')


def check():
    x={k:{COUNT:torch.tensor(k*200),MEAN:torch.tensor([[k-55.,57.-k]]),
          VAR:torch.tensor([[4.,9.]]),DEV:torch.tensor([[2.,3.]]),
          STD:torch.arange(1,9,dtype=torch.float32)/k,'learned':torch.tensor([float(k*k),-0.])} for k in YEARS}
    before={k:{n:v.clone() for n,v in block.items()} for k,block in x.items()}
    assert len({label(arm,case) for arm in ARMS for case in RECIPES})==12
    assert not identical(torch.tensor([-0.]),torch.tensor([0.]))
    for case,(epoch,scale) in RECIPES.items():
        z=parameters(x,case)
        assert identical(z[STD],x[scale][STD])
        if epoch is None:
            assert case=='average' and scale==59
            assert z[COUNT].item()==57*200 and z['learned'][0].item()==3251.
            assert torch.equal(z[MEAN],torch.tensor([[2.,0.]]))
            assert torch.equal(z[VAR],torch.tensor([[6.,11.]]))
            assert torch.equal(z[DEV],z[VAR].sqrt())
        else:
            assert all(identical(v,x[epoch][k]) for k,v in z.items() if k!=STD)
        z['learned'].zero_()
        z[STD].fill_(.1)
        assert all(identical(v,before[t][k]) for t,row in x.items() for k,v in row.items())
    reject(lambda:label('plain','59'))
    reject(lambda:label('unknown','average'))
    reject(lambda:parameters({k:v for k,v in x.items() if k!=56},'average'))
    for key,bad in ((STD,torch.zeros(8)),(DEV,torch.ones(1,2)),(COUNT,torch.tensor(211)),
                    ('learned',torch.tensor([float('nan'),.1]))):
        y=dict(x)
        y[56]={**x[56],key:bad}
        reject(lambda:parameters(y,'average'))
    print('FROZEN_PROBES_OK')


if __name__=='__main__':
    check()
