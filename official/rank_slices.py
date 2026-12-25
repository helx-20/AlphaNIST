"""Keep the original full quota history and rank only the winners of each observed opportunity."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from timing_read import authenticated
from refit_report import CODE,NAMES
from stream_read import inputs,sha
from stream_order import FIRST,CLOCK,CHECK
from capacity_order import bind

CUTS=(0,4,8,16)
COLUMNS=('count','steps','raw','adam','predicted','age')


def ranks(src,scores,mask):
    assert src.ndim==scores.ndim==mask.ndim==1 and len(src)==len(scores)==len(mask)
    assert (np.diff(src)>0).all() and np.isfinite(scores).all() and mask.dtype==bool
    pos=np.flatnonzero(mask)
    assert len(pos)<=CUTS[-1] and (scores[pos]>0.).all()
    return pos[np.lexsort((src[pos],-scores[pos]))]


def unit_rows(f,rec):
    rows=np.zeros((4,3,len(COLUMNS)))
    cursor=0
    assert tuple(q['t'] for q in f['panels'])==CHECK
    for z in f['panels']:
        if z['t']<FIRST:
            continue
        assert z['t'] in CLOCK and z['offset']==cursor
        src=z['src'].numpy()
        n=len(src)
        use=z['use'].numpy()
        assert use.shape==(n,4) and use.sum(0).tolist()==z['taken']
        gain=f['gain'][cursor:cursor+n].numpy()
        steps=f['steps'][cursor:cursor+n].numpy().mean(1)
        age=z['ages'].numpy()
        assert (steps>=1).all() and gain.shape==(n,2)
        for i in range(4):
            y=z['scores'].numpy()[src,i//2]
            order=ranks(src,y,use[:,i])
            values=np.column_stack((np.ones(n),steps,gain,y,age))
            for k,(a,b) in enumerate(zip(CUTS,CUTS[1:])):
                rows[i,k]+=values[order[a:b]].sum(0)
        cursor+=n
    assert cursor==rec['union']==len(f['steps'])==len(f['gain'])
    np.testing.assert_array_equal(rows[:,:,0].sum(1),rec['counts'])
    assert np.isfinite(rows).all()
    return rows


def breakdown(rows,summary):
    c,*v=summary['mean'][:3]
    v=np.array(v)
    assert c>0 and (v>0).all() and summary['openings']>0
    out={}
    for name,bands in zip(NAMES,rows,strict=True):
        original=summary['schedules'][name]
        assert bands[:,0].sum()==original['n']
        np.testing.assert_allclose(bands[:,1:4].sum(0),original['real'],rtol=1.e-9,atol=1.e-6)
        d=0.
        g=np.zeros(2)
        stats=[]
        for lo,hi,r in zip(CUTS[:-1],CUTS[1:],bands,strict=True):
            n=int(r[0])
            assert r[0]==n
            step,raw,adam=r[1:4]/summary['openings']
            assert n>=0 and step>=0
            cost=(v-g)/(c+d+step)
            delta=((v-g)*step-(c+d+step)*np.array([raw,adam]))/(c*v)
            stats.append(dict(start=lo+1,end=hi,n=n,totals=r.tolist(),
                         mean=(r[1:]/n).tolist() if n else None,
                         per_step=(r[2:4]/r[1]).tolist() if n else None,
                         threshold=cost.tolist(),change=delta.tolist()))
            d+=step
            g+=np.array([raw,adam])
        np.testing.assert_allclose(np.sum([p['change'] for p in stats],0),(c+d)*(v-g)/(c*v)-1.,atol=1.e-10)
        out[name]=stats
    return out


def run(jobs,root,work,pin):
    path=work/'trial76formal.json'
    name=bind(path,pin)
    result=json.loads(path.read_bytes())
    rows=[unit_rows(f,rec) for f,j,rec in authenticated(jobs,work,'formal',inputs(root,work)[:3])]
    assert len(rows)==576 and sha(path)==pin
    totals=breakdown(np.sum(rows,axis=0),result['detail'])
    for key,bands in totals.items():
        for i,metric in enumerate(('raw','adam')):
            estimate=result['stats']['scales'][metric]['differences'][key+'_minus_none']['value']
            np.testing.assert_allclose(sum(q['change'][i] for q in bands),estimate,rtol=1.e-9,atol=1.e-10)
    return dict(parent=pin,version=CODE,source=name,columns=COLUMNS,openings=result['detail']['openings'],
                mean=result['detail']['mean'][:3],ranked=totals)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(*map(Path,sys.argv[1:-1]),sys.argv[-1]),indent=1,allow_nan=False))
