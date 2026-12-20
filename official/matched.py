"""Audit the matched five-task validation and cluster paired differences by slot."""
import sys
import json
from pathlib import Path
import numpy as np
from validation_curve import sha,summarize
from five import TASKS


def compare(a,b,slots):
    rng=np.random.default_rng(7341)
    out={}
    macro=[]
    for i,name in enumerate(TASKS):
        d=b[i]-a[i]
        ids,ix=np.unique(slots[i],return_inverse=True)
        n=np.bincount(ix)
        delta=np.bincount(ix,weights=d)
        samples=[]
        for _ in range(50):
            idx=rng.integers(0,len(ids),size=(100,len(ids)))
            samples.extend(delta[idx].sum(1)/n[idx].sum(1))
        macro.append(samples)
        out[name]=dict(gained=int((d>0).sum()),lost=int((d<0).sum()),slots=len(ids),
                       pp=100*d.mean(),interval=np.percentile(np.array(samples)*100,[2.5,97.5]).tolist())
    out['macro']=dict(pp=100*(b-a).mean(),interval=np.percentile(np.mean(macro,0)*100,[2.5,97.5]).tolist())
    return out


def run(root,models):
    bank=sha(root/'bank.pt')
    stats={}
    results=[]
    assert 2<=len(models)<=5
    end=int(models[1].stem.split('_')[-1])
    assert end>47000 and end%1000==0
    keys=['valid-47000',f'guided-{end}',f'control-{end}']
    if len(models)>3:
        assert end>=49000
        keys.extend([f'guided-{end-1000}',f'control-{end-1000}'])
    for key,model in zip(keys,models):
        digest=sha(model)
        assert model.name=='model_'+key.split('-')[1]+'.pt'
        data=json.loads((root/(key+'.json')).read_text())
        assert data['bank']==bank and data['horizon_steps']==375 and data['quick_per_task']==4096
        rows=data['trials']
        assert len(rows)==8
        for j,r in enumerate(rows):
            assert r['sha']==digest and r['factor']==.9 and r['seed']==8741+j
            assert r['model']==model.name and r['excluded']==0
            assert r['lane']==list(range(2560)) and len(r['slots'])==2560
        pairing=[[r[field] for field in ('initial','lane','task','tag','slots')] for r in rows]
        if not results:
            reference=pairing
            slots=np.array([r['slots'] for r in rows]).reshape(8,5,512).transpose(1,0,2).reshape(5,-1)
        assert pairing==reference
        summary=summarize(data)
        assert summary==json.loads((root/(key+'-summary.json')).read_text())
        y=np.array([r['outcome'] for r in rows],bool).reshape(8,5,512,5)
        success=(y[:,:,:,3]&~y[:,:,:,:3].any(-1)).transpose(1,0,2).reshape(5,-1).astype(int)
        assert success.sum(1).tolist()==[v['success'] for v in summary['tasks'].values()]
        stats[key]=dict(sha=digest,**summary)
        results.append(success)
    pairs=dict(guided_minus_start=compare(results[0],results[1],slots))
    if len(results)>=3:
        pairs.update(control_minus_start=compare(results[0],results[2],slots),
                     guided_minus_control=compare(results[2],results[1],slots))
    if len(results)>3:
        pairs['guided_round']=compare(results[3],results[1],slots)
    if len(results)>4:
        pairs['control_round']=compare(results[4],results[2],slots)
    return dict(bank=bank,stats=stats,pairs=pairs)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),list(map(Path,sys.argv[2:]))),indent=2,allow_nan=False))
