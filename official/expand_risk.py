"""Pool independent training catalogs, retaining the original valid and diagnostic banks."""
import json
import sys
from pathlib import Path
import torch
from state_risk import load, digest, read, check_disjoint, fit, report
from five import TASKS


def collect(folders, model_hash, root):
    refs=[load(root/p) for p in ('eval7341/five7341.pt','validation8741/bank.pt')]
    hashes=[]
    used=set()
    records=[]
    steps=0
    for f in folders:
        bank=load(f/'bank.pt')
        for ref in refs:
            check_disjoint(bank,ref)
        refs.append(bank)
        hashes.append(digest(f/'bank.pt'))
        rows=json.loads((f/'index.json').read_text())['trials']
        if f.name.endswith('-train'):
            steps+=sum(sum(r['length']) for r in rows)
        seeds=[r['seed'] for r in rows]
        expected=16 if f.name.endswith('-train') else 8
        assert len(seeds)==expected and len(set(seeds))==expected
        streams=set(seeds)|{s+50000 for s in seeds}
        assert len(streams)==2*expected and used.isdisjoint(streams)
        used.update(streams)
        records.append(dict(folder=f.name,episodes=sum(len(r['lane']) for r in rows),
                            excluded=sum(r['excluded'] for r in rows),seeds=seeds))
    # Fill once in the same folder/row order as torch.cat. The 20-bank
    # feature tensor alone occupies about 57 GiB.
    X=torch.empty((steps,294),dtype=torch.float32)
    Y=torch.empty(steps,dtype=torch.long)
    offset=0
    counts={k:[0,0,0,0] for k in TASKS}
    for f in [folders[0],*folders[3:]]:
        x,y,t,m,_=read(f,model_hash)
        assert x.dtype==X.dtype and y.dtype==Y.dtype and x.shape==(len(y),294)
        end=offset+len(y)
        X[offset:end].copy_(x)
        Y[offset:end].copy_(y)
        offset=end
        for task,idx in zip(TASKS,(6,14,13,8,19),strict=True):
            mask=m==idx
            a=mask & (t==0)
            for j,v in enumerate((a.sum(),y[a].sum(),mask.sum(),y[mask].sum())):
                counts[task][j]+=int(v)
        del x,y,t,m
    assert offset==steps
    assert sum(v[0] for v in counts.values())==sum(r['episodes'] for r in [records[0],*records[3:]])
    assert sum(v[2] for v in counts.values())==len(Y)
    return (X,Y),hashes,records,counts


def main(prefix, model, extra):
    torch.set_num_threads(4)
    assert extra and not prefix.with_suffix('.pt').exists() and not prefix.with_suffix('.json').exists()
    folders=[prefix.with_name(prefix.name+'-'+k) for k in ('train','valid','diag')]
    folders.extend(prefix.with_name(name) for name in extra)
    assert all(f.name.endswith('-train') for f in folders[3:])
    sha=digest(model)
    train,hashes,records,counts=collect(folders,sha,prefix.parent.parent)
    valid=read(folders[1],sha)
    early={}
    net,epoch,curve=fit(train,valid,early)
    del train,valid
    update=min(early,key=early.get) if epoch==1 else epoch*max(early)
    diag=read(folders[2],sha)
    summary=dict(sha=sha,banks=hashes,extra_train=extra,records=records,
                 count_fields=['episodes','failed_episodes','steps','failed_steps'],counts=counts,
                 epoch=epoch,seed=731,valid_ce=curve,first_epoch_ce=early,best_update=update,
                 diagnostic=report(net,diag))
    with prefix.with_suffix('.pt').open('xb') as file:
        torch.save(dict(model=net.state_dict(),summary=summary),file)
    with prefix.with_suffix('.json').open('x') as file:
        json.dump(summary,file,allow_nan=False,indent=2)
    print('FITTED',prefix,update,summary['diagnostic']['start'],flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:])
