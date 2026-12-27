"""Common-input response to a positive target versus its control. No trajectory weighting."""
from pathlib import Path
import math
import torch
import numpy as np
from focus_motion import clipped
from state_risk import digest


PAIRS={'JI':('aimstep','aimzero'),'LK':('raystep','rayzero'),'GE':('meanredo','baseredo')}
DOMAINS=('all8','axis8','executed7')


def stats(a,b,u):
    """a and b are shifts from the same initial model, in the same whitened coordinates."""
    assert a.shape==b.shape==u.shape and a.ndim==2 and len(a)
    assert a.dtype==b.dtype==u.dtype==torch.double and torch.isfinite(a+b+u).all()
    def dot(x,y):
        return float((x*y).sum(1).mean())
    v=a-b
    eu=dot(u,u)
    assert eu>0.
    da=a-u
    db=b-u
    dv=v-u
    # Distinguish the position relative to the teacher from the between-policy change.
    return dict(n=len(a),target2=eu,positive2=dot(a,a),control2=dot(b,b),
                delta2=dot(v,v),cross=dot(a,b),coefficient=dot(v,u)/eu,
                actual_error2=dot(da,da),control_error2=dot(db,db),
                delta_error2=dot(dv,dv),same=int(((v*u).sum(1)>0).sum()))


def project(x,u):
    length=u.norm(dim=1)
    unit=u/torch.where(length>0.,length,1.)[:,None]
    return (unit*x).sum(1)[:,None]*unit


def measurements(start,outputs,u,task):
    x,s=start
    assert s.shape==(8,) and x.shape==u.shape==(len(task),8) and (s>0).all()
    assert torch.all((task>=0)&(task<=4))
    before=clipped(x,s)[0]
    after=clipped(x+s*u,s)[0]
    w=(after-before)/s[:7]
    base=dict(all8=u,axis8=u,executed7=w)
    shifts={}
    for m,(mu,sd) in outputs.items():
        assert sd.shape==(8,) and (sd>0).all() and mu.shape==x.shape
        d=(mu-x)/s
        shifts[m]=dict(all8=d,axis8=project(d,u),executed7=(clipped(mu,sd)[0]-before)/s[:7])
    ans={}
    for p,(a,b) in PAIRS.items():
        ans[p]=[]
        for use in [task>=0]+[task==j for j in range(5)]:
            ans[p].append({k:stats(shifts[a][k][use],shifts[b][k][use],base[k][use]) for k in DOMAINS})
    return ans


def check(paired,rows):
    def same(x,y):
        np.testing.assert_allclose(x,y,rtol=2.e-10,atol=2.e-11)
    assert set(paired)==set(PAIRS)
    for pair,(a,b) in PAIRS.items():
        groups=paired[pair]
        assert len(groups)==6
        for j,domains in enumerate(groups):
            assert set(domains)==set(DOMAINS)
            for k,m in domains.items():
                assert all(math.isfinite(v) for v in m.values())
                assert m['target2']>0 and 0<=m['same']<=m['n']
                assert min(v for key,v in m.items() if key.endswith('2'))>=0.
                a1,b1=[rows[t]['metrics'][j]['all8' if k=='axis8' else k] for t in (a,b)]
                assert a1['n']==b1['n']==m['n']
                same(m['target2'],a1['advice']**2)
                same(m['target2'],b1['advice']**2)
                same(m['coefficient'],a1['coefficient']-b1['coefficient'])
                for tag,v,e,c in [(a,'positive2','actual_error2',a1),(b,'control2','control_error2',b1)]:
                    axis=rows[tag]['axis'][j]
                    same(m[v],axis['parallel2'] if k=='axis8' else c['motion']**2)
                    same(m[e],m[v]+m['target2']*(1.-2.*c['coefficient']))
                    if k!='executed7':
                        same(m[e],axis['axis_residual2']+(axis['orthogonal2'] if k=='all8' else 0.))
                same(m['delta2'],m['positive2']+m['control2']-2.*m['cross'])
                same(m['delta_error2'],m['delta2']+m['target2']*(1.-2.*m['coefficient']))
                assert m['coefficient']**2*m['target2']<=m['delta2']+1.e-10
            for v in ['positive2','control2','delta2','actual_error2','control_error2','delta_error2']:
                assert domains['axis8'][v]<=domains['all8'][v]+1.e-10
        for k in DOMAINS:
            all_rows=groups[0][k]
            for v,x in all_rows.items():
                if v=='coefficient':
                    y=sum(g[k]['n']*g[k][v]*g[k]['target2'] for g in groups[1:])
                    y/=all_rows['n']*all_rows['target2']
                elif v in ('n','same'):
                    y=sum(g[k][v] for g in groups[1:])
                else:
                    y=sum(g[k]['n']*g[k][v] for g in groups[1:])/all_rows['n']
                same(x,y)
    for k in DOMAINS:
        for j in range(6):
            same([g[j][k]['target2'] for g in paired.values()],paired['JI'][j][k]['target2'])
    return paired


def collect(start,outputs,u,task,rows):
    d=check(measurements(start,outputs,u,task),rows)
    return dict(code=digest(Path(__file__)),pairs=d)
