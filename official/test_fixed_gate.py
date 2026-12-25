"""Boundary cases and one-factor perturbations of the fixed-law preregistration."""
from fixed_gate import choose,direction,family


def row(a,b,c,d):
    return {k:dict(value=(lo+hi)/2,sd=(hi-lo)/4,joint=[lo,hi])
            for k,(lo,hi) in zip(('raw','adam'),[(a,b),(c,d)],strict=True)}


def test():
    yes=row(-2,-1,0,1)
    no=row(1,2,-1,0)
    grey=row(-1,1,-1,1)
    assert direction(yes)=='pass' and direction(no)=='reverse'
    for r in (row(-1,0,-3,-2),row(0,1,2,3),row(-2,-1,1,2),row(1,2,-2,-1)):
        assert direction(r)=='unresolved'
    a=dict(reverse=yes,none=grey,within32=yes)
    b=dict(ten=dict(deciles=yes),slot=dict(deciles=yes,original=yes))
    c=dict(vs_ten_0=grey,vs_risk_0=grey,within_32=yes)
    d={k:dict(current=grey,uniform=grey) for k in ('ten','slot')}
    assert choose(a,b,c,d)['selected']=='slot' and choose(a,b,c,d)['train']
    for v in (dict(a,reverse=grey),dict(a,none=no)):
        assert choose(v,b,c,d)['stop']=='ten'
    for B,C in [(dict(b,ten=dict(deciles=grey)),c),(dict(b,slot=dict(b['slot'],deciles=grey)),c),
                (dict(b,slot=dict(b['slot'],original=grey)),c),(b,dict(c,vs_ten_0=no)),(b,dict(c,vs_risk_0=no))]:
        assert choose(a,B,C,d)['selected']=='ten' and choose(a,B,C,d)['train']
        assert choose(dict(a,within32=grey),B,C,d)['stop']=='split'
        assert choose(a,B,C,dict(d,slot=dict(current=no,uniform=no)))['train']
    check=choose(a,b,dict(c,within_32=grey),d)
    assert check['stop']=='split' and check['selected']=='slot' and not check['train']
    for key in ('current','uniform'):
        result=choose(a,b,c,dict(d,slot={**d['slot'],key:no}))
        assert result['selected']=='slot' and result['stop']=='transfer' and not result['train']
    s=dict(valid=True,seed=78,family=2,draws=10000,critical=2,rows={'k':yes})
    assert family(s,2,78,[('k',)])==s['rows']
    for v in [dict(s,valid=False),dict(s,invalid=2),dict(s,seed=32),dict(s,critical=1),
              dict(s,rows=dict(k=row(-1,-1,0,1))),dict(s,rows=dict(k=row(-1,2,0,float('nan'))))]:
        try:
            family(v,2,78,[('k',)])
        except AssertionError:
            continue
        raise RuntimeError('accepted corruption')
    print('Veto on either baseline, no fallback after locking, inequalities and replay failures OK')


if __name__=='__main__':
    test()
