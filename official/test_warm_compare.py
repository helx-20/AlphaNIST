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
    print('WARM_COMPARE_OK')


if __name__=='__main__':
    test()
