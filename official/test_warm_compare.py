"""Offline checks for the matched ordinary warm-up comparison."""
from copy import deepcopy
from warm_compare import prefix,BASE


def test():
    v=dict(model='model1',start=BASE,updates=1000,steps=262144000,solver_faults=0,
           optimizer={'actor_steps':1080020,'critic_steps':20000},initial_lr=.00001,
           exposure=dict(ranks=[dict(seed=s,bank=str(s),material='a',initial=str(s+100)) for s in (66,67)]),
           objective=dict(cumulative={32:[[131072,33],[131072,30]]}))
    other=deepcopy(v)
    other['model']='model2'
    other['objective']['cumulative']={'32':[[131072,33],[131072,30]]}
    assert prefix(v,other)['equal']
    other['objective']['cumulative']['32'][1][1]+=1
    assert not prefix(v,other)['equal']
    for field in ['initial','material','bank','seed','model','initial_lr','start','steps','optimizer']:
        changed=deepcopy(v)
        if field in changed:
            changed[field]=other['model']
        else:
            changed['exposure']['ranks'][1][field]='bad'
        try:
            prefix(changed,other)
        except AssertionError:
            continue
        raise AssertionError(field)
    monitor()
    print('WARM_COMPARE_OK')


def monitor():
    from unittest.mock import patch
    from types import SimpleNamespace as Obj
    from warm_compare import diagnostics
    import json
    def fake(name):
        lines=['Mean value loss: 0.0125']*100+['Mean value loss: 0.0250']*100
        if name=='warm':
            for u in [100,200]:
                for seed in [67,66]:
                    lines.append('WARM_TRACE '+json.dumps(dict(
                        seed=seed,update=u,actions=32*4096*100,above=10,batches=100,
                        target=0.,target_sq=4.,error=0.,error_sq=1.,
                        std=[.5]*7+[2.],loss_sum=2. if seed==67 else 1.)))
        return Obj(read_text=lambda:'\n'.join(lines))
    with patch('warm_compare.resolved',fake):
        a=diagnostics(1)
        b=diagnostics(2)
        assert a==b[:1] and b[1]['update']==200
        assert b[0]['printed_value_loss']['warm']!=b[1]['printed_value_loss']['warm']
        assert b[0]['value_loss']==.015 and b[0]['explained_variance']==.75
        assert b[1]['above']==20 and b[1]['arm_std']==.5


if __name__=='__main__':
    test()
