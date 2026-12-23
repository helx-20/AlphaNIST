"""Model time, refresh index and first start time are distinct. No mid-episode relabeling."""
import torch
from refresh_samples import CAP
from refresh_fit import signature
from state_risk import Risk


def first_after(tick):
    return ((tick-CAP)//1600+1)*1600+CAP


def at_refresh(info,j):
    assert isinstance(j,int) and j>0
    first=j*1600+CAP
    previous=0
    chosen=info
    for state in info['versions']:
        assert state['at']>previous and state['first']==first_after(state['at'])
        if state['first']<=first:
            chosen=state
        previous=state['at']
    return chosen


@torch.no_grad()
def snapshot(model,tick,cells,features,*,method='rolling'):
    from risk_bands import groups,checksum
    assert cells.device.type==features.device.type=='cpu' and len(features)==len(cells)
    with torch.random.fork_rng(devices=[]):
        net=Risk(3)
    net.load_state_dict(model)
    p=net.eval()(features).softmax(1)
    g=groups(cells,p,method)
    return dict(at=tick,first=first_after(tick),model=signature(model),
                probabilities=p,groups=g,group_sha=checksum(g),probability_sha=checksum(p))
