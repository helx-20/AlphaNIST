"""Verify every frozen start, selection, gradient, pair of updates, order seed and statistic."""
import hashlib
import json
from pathlib import Path
import re
import sys
import numpy as np
import torch

from whole_audit import POLICY,LAW,RISK,NETS,D,FIT,CENTER,PREFIX,sha,block,summary,form
from shuffle_stats import ARMS,analyze
from shuffle_moment import group_variance,world


PIN='9f7a7bc7b995b959e4099da7a257193939b865dd9af5b871e8757c8d628c1312'
CODE='cba8606'
TAG='fz25'
INDEX={'pilot':(14910,2),'first':(14000,64),'second':(14064,64)}
KEYS=('original','a','b')
LAB='2b21af59b17d7dd645db68b61eb457d396cfbf9f'
PROG='ca85061c5b88f49a4369e77dfc3857e8aa1e7bdf'


def check_hash(s):
    assert re.fullmatch('[0-9a-f]{64}',s)
    return s


def sequence(r,i,j,pilot):
    meta=r['replay']
    replay=meta['records']
    rng=[0,1,0] if pilot else [0,1]
    assert len(replay)==len(rng)
    for entry,k in zip(replay,rng,strict=True):
        assert entry['step']==1440020 and entry['seed']==25760000+16*i+4*j+k
        for key in ('order','normalization','actor','critic'):
            check_hash(entry[key])
        rates=entry['rates']
        assert len(rates)==20 and min(rates)>1.e-6 and max(rates)<.011 and np.isfinite(rates).all()
    assert len({a['normalization'] for a in replay})==1
    orders=tuple(a['order'] for a in replay)
    assert orders[0]!=orders[1]
    f=meta['repeat']
    if pilot:
        assert orders[0]==orders[2] and f['rates'] and replay[0]['rates']==replay[2]['rates']
        assert f['identical']==(replay[0]==replay[2]) and 0.<=f['relative']<1.e-4 and 0.<=f['peak']<1.e-4
        if f['identical']:
            assert f['peak']==f['relative']==0.
        assert 0.<=r['oracle']<1.e-4
    else:
        assert f is None and r['oracle'] is None
    row=r['row']
    assert row['gap']==r['replay_max']==0. and 0.<=row['error']<5.e-4
    assert len(row['full2'])==len(row['sum2'])==len(row['conditional'])==2
    local=[group_variance(4096*32,a,b) for a,b in zip(row['sum2'],row['full2'])]
    np.testing.assert_allclose(local,row['conditional'],rtol=1.e-12,atol=0)
    assert min(local)>0. and min(row['full2'])>0.
    vectors=[check_hash(z) for z in [r['initial_gradient'],*r['move']]]
    assert len(set(vectors))==len(vectors)==3
    joint=(vectors,[(a['actor'],a['critic'],a['normalization'],a['rates']) for a in replay])
    # update() changes running observation statistics AFTER the 20 optimizer steps.
    # Those post-rollout buffers must agree across permutations and ranks within one
    # rollout, not between different slates. Initial buffers are bound by NETS.
    stamp=(orders[:2],)
    return stamp,joint,dict(oracle=r['oracle'],row=row,orders=orders[:2],repeat=f,
                            post_buffers=replay[0]['normalization'])


def loaded(d,keys):
    assert tuple(d)==KEYS and len(keys)==3
    for k,x in zip(KEYS,keys,strict=True):
        y=d[k]
        assert y.dtype==torch.float32 and y.shape==(D,) and torch.isfinite(y).all() and y.norm()>0.
        assert hashlib.sha256(y.numpy().tobytes()).hexdigest()==x
    diff=d['a'].double()-d['b'].double()
    u=float(diff.square().sum()/2)
    assert np.isfinite(u) and u>0
    return d['original'],(d['a'].double()+d['b'].double())*.5,u


def collect(jobs,arm,part,cards,paired):
    assert arm in ARMS and part in INDEX and cards in (0,2,4,6)
    job=jobs/('Fz'+arm.capitalize()+part.capitalize()+TAG)
    log=jobs.parent/'NIST-official'
    assert sha(job/'freeze.sha')==PIN and (log/(job.name+'.out')).read_text().endswith('DONE\n')
    start,n=INDEX[part]
    text=(log/(job.name+'.log')).read_text()
    assert text.count('FROZEN_END ')==2 and text.count('FROZEN_BLOCK ')==2*n and 'SOLVER_FAULT' not in text
    assert text.count(f'HOST_RUN {job.name} {cards} {cards+1} {LAB} {PROG}')==1
    folder=job/PREFIX
    for pattern,k in [('block-*.json',2),('fork-*.pt',2),('gradient-*.pt',1)]:
        assert len(list(folder.glob(pattern)))==n*k
    mat=torch.empty((n,D),dtype=torch.float)
    shift=torch.empty((n,D),dtype=torch.double)
    records=[]
    for i in range(start,start+n):
        batch=[]
        common=None
        for j in range(2):
            f=folder/f'block-{i}-{j}.json'
            g=folder/f'fork-{i}-{j}.pt'
            r=json.loads(f.read_bytes())
            rows=torch.load(g,weights_only=True,map_location='cpu')
            sig,item=block(r,rows,arm,i,j)
            stamp,joint,proof=sequence(r,i,j,part=='pilot')
            sig=sig+stamp
            assert paired.setdefault((i,j),sig)==sig
            if common is None:
                common=joint
            assert common==joint
            batch.append(dict(rank=j,meta=sha(f),panel=sha(g),**item,**proof))
        file=folder/f'gradient-{i}.pt'
        d=torch.load(file,map_location='cpu',weights_only=True)
        v,y,u=loaded(d,common[0])
        mat[i-start].copy_(v)
        shift[i-start].copy_(y)
        s=[world([x['row']['conditional'][h] for x in batch]) for h in (0,1)]
        records.append(dict(index=i,sha=sha(file),workers=batch,vector=common[0],
                            rates=[z[-1] for z in common[1][:2]],group=s,within=u))
    return mat,shift,records


def extra(rs):
    return np.asarray([[*b['group'],b['within']] for b in rs],float)


def run(jobs,mode,gpus):
    assert mode in ('pilot','formal')
    parts=['pilot'] if mode=='pilot' else ['first','second']
    assert len(gpus)==len(parts)
    paired={}
    records={m:[] for m in ARMS}
    base=[]
    motions=[]
    terms=[]
    for p,g in zip(parts,gpus,strict=True):
        grads,delta,rows=[],[],[]
        for m in ARMS:
            v,y,rs=collect(jobs,m,p,g,paired)
            records[m].extend(rs)
            grads.append(v)
            delta.append(y)
            rows.append(extra(rs))
            del v,y
        base.append(form(torch.stack(grads)))
        del grads
        motions.append(form(torch.stack(delta)))
        del delta
        terms.append(np.stack(rows))
    assert len(set(z[2] for z in paired.values()))==len(paired)
    assert len(set(order for z in paired.values() for order in z[-1]))==len(paired)*2
    for batches in records.values():
        for b in batches:
            assert len({w['post_buffers'] for w in b['workers']})==1
    assert all(len(v)==len(paired)//2 for v in records.values())
    out=dict(mode=mode,version=CODE,source=PIN,actor=POLICY,nets=NETS,risk=RISK,law=LAW,fit=FIT,center=CENTER,
             parts=parts,cards=gpus,repetitions=len(paired)//2,traffic={m:summary(v) for m,v in records.items()},
             files=records)
    if mode=='formal':
        out['study']=analyze(np.stack(base),np.stack(motions),np.stack(terms))
    else:
        assert all(np.isfinite(x).all() for x in base+motions+terms)
        checks=[w for r in records.values() for b in r for w in b['workers']]
        out['pilot']=dict(equal=all(w['repeat']['identical'] for w in checks),
                          max_repeat=max(w['repeat']['relative'] for w in checks),
                          max_oracle=max(w['oracle'] for w in checks),max_row=max(w['row']['error'] for w in checks))
    return out


if __name__=='__main__':
    torch.set_num_threads(6)
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2],list(map(int,sys.argv[3:]))),allow_nan=False,separators=(',',':')))
