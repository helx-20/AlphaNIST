"""Training terminal exposure, never a test score or a gradient-variance proxy."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

SLOTS=262144
WIDTH=4096
PARENT='717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa'
BANK='7b956cb0825e03b34334a2fb22e755da6a4b03bc908b2db01a630fb32d00f1b4'
HISTORY={80:'db17ca0e3d8fbc2ec5a28dbddf785390b87e07a49324130d864ad2716d4e3f2b',84:'9f50388a4af6797b032736a2b7630a252c7f4477cde94b34b67211c554332f7b'}
ARMS=dict(plain='Search',mildbag='Mildbag',deepbag='Deepbag',
          backplain='Backplain',backmild='Backmild',backdeep='Backdeep')
FIELDS=['index','root','slot','safety','weight','normalized_weight','draw_multiplicity']


def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        while buf:=f.read(1<<22):
            h.update(buf)
    return h.hexdigest()


def checked(p,sha):
    assert digest(p)==sha
    return torch.load(p,map_location='cpu',weights_only=False,mmap=True)


def earlier(root):
    orig=None
    ended=np.zeros(SLOTS,dtype=np.int64)
    failed=np.zeros(SLOTS,dtype=np.int64)
    for end,sha in HISTORY.items():
        f=Path(f'reachgrowplain{end}.json')
        assert digest(f)==sha
        x=json.loads(f.read_bytes())
        assert x['source']=='growplain' and x['bank']==BANK and x['age']==end*1000
        for seed,rec in zip(x['seeds'],x['records'],strict=True):
            c=checked(root/x['job']/f'control-{seed}.pt',rec)['slots']
            assert list(c['fields'])[:4]==['steps','completed','failed','safety']
            cells=c['cells'].numpy().copy()
            assert orig is None or np.array_equal(orig,cells)
            orig=cells
            ended+=c['counts'][1,:,1].numpy()
            failed+=c['counts'][1,:,2].numpy()
    assert ended.sum()==35728420 and failed.sum()==979615 and ended.min()>=2
    history=(failed>0).astype(np.int64)+(failed==ended).astype(np.int64)
    assert np.bincount(history).tolist()==[104964,157107,73]
    return orig,history


def failed_rows(rows,resets,offset,nslot=SLOTS,width=WIDTH):
    assert len(offset)==len(resets) and rows.shape[1:]==(7,) and resets.shape[1:]==(2,)
    assert np.isfinite(rows).all() and (rows[:,4:6]>0).all()
    r=rows[:,:4].astype(np.int64)
    assert np.array_equal(r,rows[:,:4])
    end,root,slot,safety=r.T
    assert (np.diff(resets[:,0])>0).all() and (np.diff(end)>0).all()
    assert (slot>=0).all() and (slot<nslot).all() and np.isin(safety,[0,1]).all()
    assert len(np.unique(root))==len(root) and ((end-root)%width==0).all()
    i=np.searchsorted(resets[:,0],root)
    assert (i<len(resets)).all() and np.array_equal(resets[i,0],root)
    assert np.array_equal(resets[i,1],slot)
    j=np.searchsorted(resets[:,0],end+width)
    assert (j<len(resets)).all() and np.array_equal(resets[j,0],end+width)
    prior=offset[i]
    assert (prior>=0).all() and (prior<=342).all()
    length=(end-root)//width+1
    assert (length>0).all() and (length+prior<=350).all()
    assert ((length+prior)[safety==0]==350).all()
    return dict(slot=slot,safety=safety,prior=prior,length=length,
                end=end,raw=rows[:,4],loss=rows[:,5])


def arm_rows(root,tag,u,cells):
    stem=ARMS[tag]+'GrowplainS80U'+str(u)
    base=root/stem
    src=Path(stem+'.json')
    a=json.loads(src.read_bytes())
    assert a['parent']==PARENT and a['stem']==stem and a['bank']==BANK and a['solver_faults']==0
    assert a['entropy_on']==u and a['entropy_off']==0 and a['ticks']==32*u and a['age']==84000+u
    assert [x['seed'] for x in a['ranks']]==[80,81]
    both=[]
    counts=np.zeros((len(cells),4),np.int64)
    for rank in a['ranks']:
        s=rank['seed']
        c=checked(base/f'control-{s}.pt',rank['record'])
        tape=checked(base/f'pool-{s}.pt',rank['tape'])
        v=checked(base/f'coverage-control-{s}.pt',rank['coverage'])
        assert c['seed']==tape['seed']==s and c['bank']==tape['bank']==BANK
        assert v['loss'] and v['n']==WIDTH and c['ticks']==v['ticks']==32*u and list(v['fields'])==FIELDS
        slots=c['slots']
        assert np.array_equal(slots['cells'].numpy(),cells) and not slots['counts'][[0,2]].any()
        assert list(slots['fields'])[:4]==['steps','completed','failed','safety']
        z=slots['counts'][1,:,:4].numpy()
        counts+=z
        resets=c['draw_summary']['resets'].numpy()
        assert len(resets)==WIDTH+rank['completed'] and np.array_equal(resets[:WIDTH,0],np.arange(WIDTH))
        assert (resets[:,0]<WIDTH*(1+u*32)).all()
        offset=np.zeros(len(resets),np.int64)
        assert ('recovery' in tape)==tag.startswith('back')
        if 'recovery' in tape:
            offset[WIDTH:]=tape['recovery']['rows'][:,1].numpy()
        d=failed_rows(v['rows'].numpy(),resets,offset)
        k=d['slot']
        assert (d['end']<WIDTH*32*u).all()
        assert len(k)==rank['raw_failures']==rank['unique_failed_starts']
        assert np.unique(k).size==rank['distinct_failed_slots']
        assert np.array_equal(np.bincount(k,minlength=len(cells)),z[:,2])
        assert np.array_equal(np.bincount(k,weights=d['safety'],minlength=len(cells)),z[:,3])
        assert z[:,3].sum()==rank['safety'] and z[:,0].sum()==rank['steps']==WIDTH*32*u
        assert np.isclose(d['loss'].sum(),rank['normalized_failure_weight'],rtol=1e-8,atol=1e-8)
        both.append(d)
    return dict(sha=digest(src),actor=a['model']['sha']),counts,{k:np.concatenate([d[k] for d in both]) for k in both[0]}


def exposure(d,mask,seen):
    k=d['slot'][mask]
    y=d['safety'][mask]!=0
    n=d['length'][mask]
    fresh=d['prior'][mask]==0
    s=np.unique(k)
    info=dict(total=len(k),distinct=len(s),historical=int(seen[k].sum()),
              historical_distinct=int(seen[s].sum()),safety=int(y.sum()),
              safety_by_age=np.bincount(np.searchsorted([8,32,128],n[y]),minlength=4).tolist(),
              restart=int((~fresh).sum()),restart_unsafe=int((y&~fresh).sum()),
              regular_short=int((fresh&y&(n<=8)).sum()))
    for name in ['raw','loss']:
        w=d[name][mask]
        total=float(w.sum())
        u=np.bincount(k,weights=w,minlength=len(seen))
        info[name]=dict(mass=total,squares=float(w@w),slotsquares=float(u@u),
                        ess=total**2/(w@w) if len(k) else None,
                        slot_ess=total**2/(u@u) if len(k) else None,
                        new_mass=float(w[~seen[k]].sum()))
    return info


def group(cells,seen,counts,d):
    history=seen
    seen=history>0
    task=cells%5
    def one(mask):
        m=mask[d['slot']]
        x=exposure(d,m,seen)
        steps,ends,bad,safe=counts[mask].sum(0).tolist()
        assert bad==x['total'] and safe==x['safety'] and safe<=bad<=ends
        x.update(steps=steps,completed=ends,drawn_distinct=int((counts[mask,0]>0).sum()),
                 completed_distinct=int((counts[mask,1]>0).sum()))
        return x
    q=one(task>=0)
    q['tasks']=[one(task==k) for k in range(5)]
    q['history']={label:one(history==k) for k,label in enumerate(('success_only','mixed','failure_only'))}
    for k in ['steps','completed','total','distinct','historical_distinct','safety','restart','regular_short']:
        assert q[k]==sum(t[k] for t in q['history'].values())
    for k in ['steps','completed','total','distinct','historical_distinct','safety','restart','regular_short']:
        assert q[k]==sum(t[k] for t in q['tasks'])
    for name in ['raw','loss']:
        for k in ['mass','squares','slotsquares','new_mass']:
            assert np.isclose(q[name][k],sum(t[name][k] for t in q['tasks']),rtol=1e-10)
    return q


if __name__=='__main__':
    torch.set_num_threads(2)
    folder,n,kind,out=sys.argv[1:]
    n=int(n)
    assert n in (36,4000) and kind in ('base','back')
    root=Path(folder)/'target20/search'
    cells,seen=earlier(root)
    result=dict(parent=PARENT,bank=BANK,history=HISTORY,updates=n,kind=kind,arms={})
    for tag in ARMS:
        if tag.startswith('back')!=(kind=='back'):
            continue
        source,counts,terms=arm_rows(root,tag,n,cells)
        z=group(cells,seen,counts,terms)
        z['source']=source
        result['arms'][tag]=z
        print(tag,z['total'],z['distinct'],z['historical_distinct'],z['loss']['ess'],z['loss']['slot_ess'])
    with open(out,'x') as f:
        json.dump(result,f,indent=2,sort_keys=True,allow_nan=False)
        f.write('\n')
