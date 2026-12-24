"""Test frozen reset rankings on subsequent completed training cohorts, never on the five evaluation banks."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from frequency_clock import BLOCK,OPEN,ORIGINAL,SIZE,WIDTH,fingerprint,file_hash,read_run,tape

CUTS=(.01,.10)
LIFE=350


def schedule(i,plan=ORIGINAL):
    """No look-ahead. Even when no switch occurred, apply the same boundary to both donors."""
    assert 0<=i<plan.periods
    lo=i*BLOCK+int(i>0)
    hi=(i+1)*BLOCK-LIFE
    return lo,hi


def labels(i,plan=ORIGINAL):
    """The 1k arm has a table at every boundary, the 2k arm only at even ones."""
    assert 0<=i<plan.periods
    start=plan.start//1000
    name=lambda j:plan.shared if j==0 else 'one'+str(start+j)
    active=[name(i)]
    if i>0:
        active.append(name(i-1))
    active.append('two'+str(start+i//2*2) if i>=2 else plan.shared)
    return list(dict.fromkeys(active))


def top(q,p):
    """Keep fractional ties by target probability, independent of all future labels."""
    assert p.ndim==q.ndim==1 and len(p)==len(q)>0
    for a in (q,p):
        assert np.isfinite(a).all() and a.min()>0 and abs(a.sum()-1)<1.e-10
    order=np.argsort(-q,kind='stable')
    c=p[order].cumsum()
    out=[]
    for cut in CUTS:
        edge=q[order[np.searchsorted(c,cut)]]
        above=q>edge
        at=q==edge
        fraction=(cut-p[above].sum())/p[at].sum()
        assert -1.e-8<=fraction<=1+1.e-8
        keep=np.where(at,np.clip(fraction,0.,1.),above.astype(np.float64))
        assert abs(p@keep-cut)<1.e-10
        out.append(keep)
    assert (out[0]<=out[1]).all()
    return np.stack(out)


def resolve(raw,rows,edges,tables,p,ticks,width):
    """A natural failure has exactly one physical birth. A switch-tick reset used the older table."""
    assert rows.ndim==2 and rows.shape[1]==7 and np.isfinite(rows).all()
    end,who,slot,safe=rows[:,:4].astype(np.int64).T
    assert np.array_equal(rows[:,:4],np.stack([end,who,slot,safe],1))
    assert np.isin(safe,[0,1]).all() and (np.diff(end)>0).all()
    assert end.max()<ticks*width and who.min()>=0 and np.unique(who).size==len(who)
    assert (who%width==end%width).all()
    birth=who//width
    delay=end//width-birth
    assert delay.min()>=0 and delay.max()<LIFE and np.all(delay[safe==0]==LIFE-1)
    assert len(tables)==len(edges)+1
    at=raw[:,0].astype(np.int64)
    assert np.all(at>=0) and (at//width).max()<=ticks
    # Lanes may be emitted in any order within one tick.
    order=at.argsort(kind='stable')
    seq=at[order]
    assert (np.diff(seq)>0).all()
    index=np.searchsorted(seq,who)
    assert index.max()<len(seq) and np.array_equal(seq[index],who)
    assert np.array_equal(raw[order[index],1],slot) and slot.min()>=0 and slot.max()<len(p)
    v=np.searchsorted(edges,birth,side='left')
    ratio=p[slot]/tables[v,slot]
    assert np.array_equal(ratio.astype(np.float32),rows[:,4])
    # Keep full precision p/q for this diagnostic after checking the actual training weight.
    return birth,end//width,slot,safe,ratio


def bins(first,last,when,ids,outcomes,p,q):
    birth,terminal,slot,safe,ratio=outcomes
    a,b=np.searchsorted(when,[first,last+1])
    assert 0<=a<b<=len(when)
    use=(birth>=first)&(birth<=last)
    assert np.all(terminal[use]<=last+LIFE-1)
    assert np.array_equal(ratio[use],p[slot[use]]/q[slot[use]])
    counts=np.bincount(ids[a:b],minlength=len(p))
    failed=np.bincount(slot[use],minlength=len(p))
    unsafe=np.bincount(slot[use],weights=safe[use],minlength=len(p))
    assert (failed<=counts).all() and (unsafe<=failed).all()
    mass=np.stack([counts,failed,unsafe,failed-unsafe]).astype(np.float64)*(p/q)
    assert np.isclose(mass[1].sum(),ratio[use].sum(),rtol=1.e-12,atol=1.e-9)
    return mass,dict(first=int(a),after=int(b),starts=int(b-a),failed=int(use.sum()),
                     safety=int(unsafe.sum()),timeout=int(failed.sum()-unsafe.sum()))


def score(mass,keep):
    total=mass.sum(1)
    assert mass.ndim==2 and mass.shape[0]==4 and keep.shape==(2,mass.shape[1])
    assert total.min()>0 and np.isclose(total[1],total[2:].sum())
    kept=keep@mass.T
    assert (kept>=0).all() and (kept[0]<=kept[1]+1.e-7).all()
    result=[]
    for cut,row in zip(CUTS,kept,strict=True):
        share=row/total
        assert np.all(share<=1+1.e-8) and row[0]>0
        result.append(dict(cut=cut,birth_share=share[0],coverage=share[1],safety=share[2],
                           timeout=share[3],failure_rate=row[1]/row[0],kept=row.tolist()))
    return result


def compare(mass,names,keeps):
    res={k:score(mass,keeps[k]) for k in names}
    diffs={}
    for i,a in enumerate(names):
        for b in names[i+1:]:
            diffs[a+'-'+b]=[x['coverage']-y['coverage'] for x,y in zip(res[a],res[b],strict=True)]
    if len(names)==3:
        x,y,z=diffs.values()
        np.testing.assert_allclose(np.add(x,z),y,rtol=0.,atol=1.e-14)
    return dict(total=mass.sum(1).tolist(),scores=res,delta=diffs)


def rank(root,key,audit,j,plan=ORIGINAL):
    stem,_,edges=plan.trials[key]
    folder=root/'target20'/'search'/stem
    seed=plan.seeds[j]
    proof=audit['ranks'][j]
    data={}
    for kind,digest in (('control','record'),('coverage-control','coverage')):
        path=folder/f'{kind}-{seed}.pt'
        assert file_hash(path)==proof[digest]
        data[kind]=torch.load(path,weights_only=True,map_location='cpu',mmap=True)
    rec,bill=data.values()
    assert rec['ticks']==bill['ticks']==plan.ticks and rec['seed']==proof['seed']==seed
    assert rec['mode']=='control' and rec['material']==proof['material']
    assert rec['initial']==proof['initial']==audit['initial'][j] and rec['bank']==audit['bank']
    assert bill['fields']==['index','root','slot','safety','weight','normalized_weight','draw_multiplicity']
    assert bill['n']==WIDTH and bill['loss'] is True
    p,q=rec['p'],rec['q']
    assert fingerprint(p,q)==audit['reference']['table'] and p.shape==(SIZE,) and p.dtype==torch.float64
    v,count=torch.unique(p,return_counts=True)
    assert len(v)==5 and torch.max((v*count-.2).abs())<1.e-14
    ds=rec['draw_summary']
    _,ids,at,offset=tape(ds,seed,edges,plan.ticks,q)
    assert offset==proof['versions']==[r['offsets'][j] for r in audit['changes']]
    assert len(ids)==proof['total_draws'] and torch.equal(rec['first'],ids[:WIDTH].long())
    tables=ds['versions']
    names=[plan.shared]+[key+str(plan.start//1000+i//BLOCK) for i in edges]
    assert len(names)==len(tables)
    for a,b,c in zip(tables[:-1],tables[1:],audit['changes'],strict=True):
        assert abs((a-b).abs().sum().item()/2-c['tv'])<1.e-12
    p=p.numpy()
    rows=bill['rows'].numpy()
    assert rows.shape==(proof['raw_failures'],7) and rows[:,3].sum()==proof['safety']
    outcomes=resolve(ds['resets'].numpy(),rows,edges,tables.numpy(),p,plan.ticks,WIDTH)
    assert len(outcomes[0])==proof['unique_failed_starts']
    periods=[]
    for i in range(plan.periods):
        first,last=schedule(i,plan)
        a,b=np.searchsorted(edges,[first,last],side='left')
        assert a==b and names[a] in labels(i,plan)
        mass,info=bins(first,last,at.numpy(),ids.numpy(),outcomes,p,tables[a].numpy())
        periods.append((mass,dict(info,seed=seed,active=names[a])))
    return p.copy(),{k:t.numpy().copy() for k,t in zip(names,tables,strict=True)},periods


def collect(root,key,audit,cache,plan=ORIGINAL):
    total=[np.zeros((4,SIZE)) for _ in range(plan.periods)]
    samples=[[] for _ in range(plan.periods)]
    for j in range(2):
        p,versions,periods=rank(root,key,audit,j,plan)
        for name,value in {'p':p,**versions}.items():
            assert np.array_equal(value,cache.setdefault(name,value))
        for i,(mass,info) in enumerate(periods):
            total[i]+=mass
            samples[i].append(info)
    for a,b in samples:
        assert a['active']==b['active']
    return total,samples


def run(root,folder,lock,plan=ORIGINAL):
    source=plan.parent(lock)
    cache={}
    runs={}
    summary={}
    for key in plan.trials:
        audit,meta=read_run(key,folder,source,plan)
        assert audit['bank']==audit['reference']['bank']
        runs[key]=collect(root,key,audit,cache,plan)
        summary[key]=dict(stem=meta['stem'],audit=meta['audit'],records=[
            {k:r[k] for k in ['seed','record','coverage']} for r in audit['ranks']])
    p=cache.pop('p')
    used=set().union(*(set(labels(i,plan)) for i in range(plan.periods)))
    terminal={k+str(plan.stop//1000) for k,(_,_,ticks) in plan.trials.items() if ticks[-1]==plan.ticks}
    assert not used & terminal and set(cache)==used | terminal
    # Terminal versions have zero draws. Do not use them to rank earlier data.
    for name in terminal:
        cache.pop(name)
    keep={k:top(q,p) for k,q in cache.items()}
    tables={k:fingerprint(torch.from_numpy(p),torch.from_numpy(q)) for k,q in cache.items()}
    assert tables[plan.shared]==source['table']
    events=[]
    for i in range(plan.periods):
        first,last=schedule(i,plan)
        donors={}
        for key,(masses,samples) in runs.items():
            cmp=compare(masses[i],labels(i,plan),keep)
            donors[key]=dict(cmp,active=samples[i][0]['active'],ranks=samples[i])
        events.append(dict(age=plan.start+i*1000,first=first,last=last,tables=labels(i,plan),donors=donors))
    return dict(lock=plan.lock,actor=source['actor'],runs=summary,target='0.2 / task size',cuts=CUTS,
                measures=['births','failed','safety','timeout'],tables=tables,events=events)


if __name__=='__main__':
    assert len(sys.argv)==3 or sys.argv[3:]==['--open72']
    plan=OPEN if len(sys.argv)==4 else ORIGINAL
    torch.set_num_threads(4)
    print(json.dumps(run(Path(sys.argv[1]),Path('.'),Path(sys.argv[2]),plan),indent=2,allow_nan=False))
