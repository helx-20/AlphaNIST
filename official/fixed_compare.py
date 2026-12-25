"""Verify cross-arm common randomness by reset index and measure actual available opportunities."""
from hashlib import sha256
from pathlib import Path
import json
import sys

import numpy as np
import torch
from fixed_draw import CAP,ORIGIN,PINS,TAGS,admitted,prob
from fixed_integrity import capacity
from state_risk import digest,load


def signature(a):
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def summary(first,n,tag,pin,gate):
    name=f'Renew{tag.capitalize()}S{first}U{n}'
    path=Path(name+'.json')
    report=json.loads(path.read_bytes())
    assert Path(name+'.out').read_text().splitlines()[-1]=='DONE'
    assert report['stem']==name and report['log']==digest(Path(name+'.log'))
    assert report['updates']==n==report['entropy_on'] and not report['entropy_off']
    assert report['fixed_tag']==tag and report['fixed_gate']==pin
    assert report['restart']['shadow']==(tag==TAGS[0]) and report['solver_faults']==0
    assert report['age']==(72000 if first==74 else 76000)+n and report['total']['steps']==8192*32*n
    assert report['start']==report['parent'] and (report['parent']==ORIGIN)==(first==74)
    assert report['fixed_law']==gate['law'] and len(report['buffers'])==4
    assert report['fit']==gate['fit'] and report['limit']==CAP
    assert all(report['reference'][k]==PINS[gate['selected']][k] for k in ('table','ratio'))
    assert [r['fit']['at'] for r in report['refresh']]==([512,1152] if n==36 else [64000,128000])
    assert all(r['tv']==0. for r in report['refresh'])
    return report,digest(path)


def trace(root,report,j,q):
    folder=root/'target20'/'search'/report['stem']
    row=report['ranks'][j]
    seed=row['seed']
    draws=folder/f'tree-{seed}.pt'
    tape=folder/f'pool-{seed}.pt'
    assert digest(draws)==row['record'] and digest(tape)==row['tape']
    d=load(draws)
    v=d['draw_summary']
    p=d['p'].numpy()
    assert v['total']==row['total_draws'] and v['seed']==seed+760000
    assert np.array_equal(d['q'].numpy(),q) and all(np.array_equal(x.numpy(),q) for x in v['versions'])
    a=v['resets'][:,1].numpy().copy()
    u=np.concatenate([v[k].numpy() for k in ('uniforms','remaining_uniforms')])
    assert signature(u)==row['full_uniform_stream'] and len(u)==((len(a)+65535)//65536)*65536
    assert len(a)==v['total']
    cdf=q.cumsum()
    cdf[-1]=1.
    for i in range(0,len(a),65536):
        np.testing.assert_array_equal(a[i:i+65536],np.searchsorted(cdf,u[i:min(len(a),i+65536)],side='right'))
    del v,d
    r=load(tape)
    shadow=report['restart']['shadow']
    z=r['budget'].numpy()
    potential=capacity(z,shadow)
    assert potential==row['branches']['potential'] and len(z)==report['ticks']//8-1
    assert z[:,3].sum()==r['skipped']==row['branches']['copies']==(0 if shadow else potential)
    age=r['panels'][8]['age'].numpy()
    score=r['scores'][0].numpy()
    source=np.flatnonzero((age==8)&(score>0))
    # A lane ending before step eight cannot be eligible at the first decision.
    assert z[0,0]==(age==8).sum() and z[0,1]==(age==0).sum() and z[0,2]==min(CAP,len(source))
    k=min(int(z[0,2]),int(z[0,1])//2)
    pick=source[np.argsort(-score[source],kind='stable')[:k]]
    actual=r['moves'][:k,1].numpy()
    if not shadow:
        assert np.array_equal(pick,actual)
    else:
        assert not len(actual)
    return dict(raw=u,slots=a,scores=score.copy(),age=age.copy(),p=p,pick=pick,
                total=potential,used=int(r['skipped']),steps=row['branches']['second']['steps'])


def compare(l,r):
    n=min(len(l['slots']),len(r['slots']))
    m=min(len(l['raw']),len(r['raw']))
    assert n>=4096 and m>=n and m%65536==0
    assert np.array_equal(l['p'],r['p'])
    assert np.array_equal(l['raw'][:m],r['raw'][:m])
    assert np.array_equal(l['slots'][:n],r['slots'][:n])
    both=(l['age']==8)&(r['age']==8)
    gap=np.abs(l['scores']-r['scores'])
    assert np.isfinite(gap).all()
    return dict(resets=n,generated=m,raw=signature(l['raw'][:m]),slots=signature(l['slots'][:n]),
                available=list(map(len,[l['pick'],r['pick']])),
                common=int(np.intersect1d(l['pick'],r['pick']).size),shared=int(both.sum()),
                same_age=int((l['age']==r['age']).sum()),same_score=int((both&(gap==0)).sum()),
                max_gap=float(gap[both].max(initial=0)),
                potential=[t['total'] for t in (l,r)],copies=[t['used'] for t in (l,r)],
                extra_steps=[t['steps'] for t in (l,r)])


def paired(root,source,first,n):
    assert first in (74,76) and n in (36,4000)
    gate=json.loads(source.read_bytes())
    pin=digest(source)
    q=prob(admitted(gate))
    (a,x),(b,y)=(summary(first,n,tag,pin,gate) for tag in TAGS)
    fields=['sim','code','bank','initial','first','entropy_on','center','rule','ticks']
    if first==74:
        fields+=['start','initial_lr']
    else:
        assert a['start']!=b['start']
    assert all(a[k]==b[k] for k in fields)
    rows=[]
    for j in (0,1):
        left,right=(trace(root,v,j,q) for v in (a,b))
        row=compare(left,right)
        one,two=a['actions'][j],b['actions'][j]
        assert one['seed']==two['seed']==j+first
        assert a['ranks'][j]['material']==b['ranks'][j]['material']
        equal={k:sum(l==r for l,r in zip(one[k],two[k],strict=True)) for k in ('before','after','actions')}
        if one['before'][0]==two['before'][0]:
            assert equal['before']==equal['after']==32 and one['update']==two['update']
            if first==74:
                assert one['actions'][0]==two['actions'][0]
        rows.append(dict(seed=j+first,shared_actions=equal,**row))
    return dict(gate=pin,law=gate['selected'],first=first,updates=n,code=a['code'],inputs=[x,y],
                arms=[v['stem'] for v in (a,b)],comparison=rows)


if __name__=='__main__':
    torch.set_num_threads(4)
    print(json.dumps(paired(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4])),
                     allow_nan=False,indent=1))
