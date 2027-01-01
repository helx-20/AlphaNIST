"""Which failures can a deterministic multiplier based only on the initial slot avoid?"""
from hashlib import sha256
from itertools import combinations
import sys,json
from pathlib import Path
import numpy as np

RATES=(100,60,50,45,40,35,30)
PARENT='a5f00cc44471e8201b8c30f20b04c6814545b1b875755da5aef7ee6507303bd5'
SLOT='371bec61278c10f06517d35c38370923373863fb37fdcc6d03f62bcca7b38fa3'


def read_cases(root,archive):
    path=archive/'lowCheck139.json'
    assert sha256(path.read_bytes()).hexdigest()==PARENT
    d=json.loads(path.read_bytes())
    keys=d['order']
    assert [round(100*d['scale'][k]) for k in keys]==list(RATES)
    y=np.empty((5,5,4096,7),np.int8)
    slots=np.empty(y.shape[:-1],np.int64)
    for b,r in enumerate(d['records']):
        for j,k in enumerate(keys):
            raw=(root/'fiveBanks'/str(r['seed'])/(k+'.json')).read_bytes()
            assert sha256(raw).hexdigest()==r['models'][k]['record']
            t=json.loads(raw)['trials']
            sig=[(x['slots'],x['task'],x['lane'],x['initial'],x['seed'],x['flags']) for x in t]
            if j==0:
                fixed=sig
                slots[b]=np.array([x['slots'] for x in t]).reshape(8,5,512).transpose(1,0,2).reshape(5,4096)
            assert sig==fixed
            raw_y=np.array([x['outcome'] for x in t]).reshape(8,5,512,5).transpose(1,0,2,3).reshape(5,4096,5)
            bad,force,out,success,timeout=np.moveaxis(raw_y.astype(bool),-1,0)
            ok=success&~(bad|force|out)
            label=np.stack((ok,force,(bad|out)&~force,timeout&~(ok|bad|force|out)))
            assert np.all(label.sum(0)==1)
            y[b,:,:,j]=label.argmax(0)
    assert sha256(slots.astype('<i8').tobytes()).hexdigest()==SLOT
    for j,k in enumerate(keys):
        assert [np.bincount(a.ravel(),minlength=4).tolist() for a in y[...,j].transpose(1,0,2)]==d['counts'][k]
    return slots,y,d


def lookup(slots,bad,train):
    """Exclude this trial at ALL noise levels before choosing. Break ties by other banks then larger factor."""
    assert slots.ndim==1 and bad.shape==(len(slots),len(train))
    assert np.issubdtype(bad.dtype,np.integer) and np.isin(bad,[0,1]).all()
    ids,rev,n=np.unique(slots,return_inverse=True,return_counts=True)
    counts=np.zeros((len(ids),len(train)),np.int64)
    np.add.at(counts,rev,bad)
    without=counts[rev]-bad
    order=np.argsort(train,kind='stable')
    choice=order[without[:,order].argmin(1)]
    saved=bad[:,order[0]]
    test=bad[np.arange(len(slots)),choice]
    same=bad.min(1)
    floor=counts.min(1)
    per_slot=np.bincount(rev,weights=same,minlength=len(ids)).astype(np.int64)
    assert (per_slot<=floor).all() and (choice[n[rev]==1]==order[0]).all()
    evidence=without.sum(1)>0
    identifiable=without[:,order[0]]>0
    assert not (choice[~identifiable]!=order[0]).any()
    no_record=n[rev]==1
    def signal(x):
        return int(((saved>0)&x).sum())
    def bound(x):
        return int(np.where(x,same,saved).sum())
    return counts,dict(alone=signal(no_record),clear=signal(~evidence&~no_record),
                       other=signal(evidence&~identifiable),own=signal(identifiable),
                       available=int(evidence.sum()),reachable=int(identifiable.sum()),
                       bound_any=bound(evidence),bound_own=bound(identifiable),
                       slots=len(ids),one=int((n==1).sum()),fixed=int(saved.sum()),test=int(test.sum()),
                       changed=int((choice!=order[0]).sum()),help=int(((saved==1)&(test==0)).sum()),
                       harm=int(((saved==0)&(test==1)).sum()),extra_slots=int((floor>per_slot).sum()),
                       impossible=int(floor.sum()),common=int(same.sum()))


def frontier(counts):
    result=[]
    for size in range(1,counts.shape[1]+1):
        rows=[(int(counts[:,x].min(1).sum()),x) for x in combinations(range(counts.shape[1]),size)]
        v,k=min(rows)
        result.append(dict(size=size,minimum=v,rates=[RATES[j] for j in k],ties=sum(x==v for x,y in rows)))
    return result


def main(root,archive):
    slots,y,d=read_cases(root,archive)
    bad=(y!=0).astype(np.int64)
    tasks=bad.sum(2)
    parts=[]
    pool=[]
    for b in range(5):
        train=np.delete(tasks,b,axis=0).sum(0)
        for t in range(5):
            score,row=lookup(slots[b,t],bad[b,t],train[t])
            assert row['fixed']==d['choices']['folds'][b]['task_fail'][t]
            assert row['fixed']-row['test']==row['help']-row['harm']
            pool.append(score)
            parts.append(row)
    def combine(rows):
        return {k:sum(x[k] for x in rows) for k in rows[0]}
    by_task=[combine(parts[t::5]) for t in range(5)]
    by_bank=[combine(parts[t:t+5]) for t in range(0,25,5)]
    allrows=combine(parts)
    assert allrows==combine(by_task)==combine(by_bank)
    assert allrows['slots']==d['slots']==37530 and allrows['one']==8383
    assert allrows['fixed']==d['choices']['held_task'] and allrows['common']==d['choices']['common_failure']
    assert sum(allrows[k] for k in ('alone','clear','other','own'))==allrows['fixed']
    assert allrows['common']<=allrows['bound_any']<=allrows['bound_own']<=min(allrows['fixed'],allrows['test'])
    f=frontier(np.concatenate(pool))
    assert f[0]['minimum']==d['choices']['fixed'] and f[-1]['minimum']==allrows['impossible']
    assert allrows['common']<=allrows['impossible']<=d['choices']['oracle']
    assert all(a['minimum']>=b['minimum'] for a,b in zip(f,f[1:]))
    return dict(origin=PARENT,slots=SLOT,n=d['trials'],tasks=d['tasks'],observed=allrows,
                by_task=by_task,by_bank=by_bank,frontier=f,cells=parts,
                fixed=d['choices']['fixed'],task_min=d['choices']['oracle'],common_types=d['choices']['types'])


if __name__=='__main__':
    print(json.dumps(main(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))
