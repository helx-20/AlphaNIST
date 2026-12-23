"""Validate endpoint choice separately for the step and first-observation policies."""
from copy import deepcopy
from route_report import combined


def fixture():
    lock=dict(early={},confirm={},pooled={},decision={},interior={})
    for key,level,loss,fraction in [('new',-1,50,1),('old',1,110,0),('step',.03,50,.2),('start',.11,51,.3)]:
        arm=[8192-loss,loss-10,10]
        for mode,n in [('early',1),('confirm',1),('pooled',2)]:
            lock[mode][key]=dict(level=level,by_task=[[i*n for i in arm] for _ in range(5)],
                                  success=arm[0]*n*5,total=8192*n*5,actions=n*1000000,
                                  switched=int(key=='step')*777*n,excluded=0,
                                  new=int(n*1000000*fraction),macro=arm[0]/8192)
    for k in ('step','start'):
        lock['interior'][k]=lock['pooled'][k]
        lock['decision'][k]=lock['pooled']['new' if k=='start' else 'step']
    return lock


def test():
    from fixed_five import SEEDS
    from route_report import bank_change
    transition=[[20188,90,42],[97,10,0],[46,0,7]]
    assert sum(map(sum,transition))==20480
    effect=dict(won=715,lost=660,by_bank=[11]*5)
    case=dict(seeds=list(SEEDS),counts=dict(new=dict(success=20320*5),step=dict(success=20331*5)),
              pairs=dict(step_minus_new=dict(candidate='step',reference='new',by_bank=[transition]*5,
                                             outcomes=dict(clean=effect))))
    assert bank_change(case,'step')==[(20320,143,132)]*5
    effect['by_bank'][0]+=1
    try:
        bank_change(case,'step')
    except AssertionError:
        pass
    else:
        raise AssertionError('bank check')
    data=fixture()
    assert combined(data)==dict(step='step',start='new')
    for k in ('success','switched','new','excluded','level','macro','by_task','decision'):
        bad=deepcopy(data)
        if k=='decision':
            bad['decision']['step']=bad['pooled']['new']
        elif k=='by_task':
            bad['confirm']['old'][k][0][0]-=1
        else:
            bad['pooled']['step'][k]+=1
        try:
            combined(bad)
        except AssertionError:
            continue
        raise AssertionError(k)


if __name__=='__main__':
    test()
    print('PASS combined validation counts, endpoints and threshold choice')
