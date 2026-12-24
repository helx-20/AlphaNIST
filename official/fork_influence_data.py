"""Join the same frozen ratio score across disjoint cohorts. Preserve each original estimate."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from cycle_fit import read,PREFIX
from freeze_report import sha
from cycle_rule import MAX,REF,POP,TIMES
from fork_head import merit
from factor_report import classify
from cycle_factor import FLAGS
from fork_influence import diagnose

DESIGNS={'head':('fz10',4000,1,4,'head'),'factor':('fz12',5000,4,5,'joint'),
         'net':('fz14',7000,4,5,'ratio')}


def analyze(jobs,proof,key,seen):
    version,start,j,tally,rule=DESIGNS[key]
    source=json.loads(proof.read_bytes())
    assert source['batches']==64 and not source['pilot']
    assert [(z['index'],z['rank']) for z in source['raw']]==[(i,r) for i in range(start,start+64) for r in range(2)]
    rows=[]
    pairs=[]
    for z in source['raw']:
        i,r=z['index'],z['rank']
        path=jobs/('FzJudge'+('First' if i<start+32 else 'Second')+version)
        assert sha(path/'freeze.sha')==source['source']
        folder=path/PREFIX
        a,h=read(folder,i,r,'judge')
        f=folder/f'fit-{i}-{r}.pt'
        assert h==z['sha'] and sha(f)==z['file']==a['file']
        assert a['random']==z['random'] and z['random'] not in seen
        seen.add(z['random'])
        assert a['head']==source['head'] and a['calibration']==source['fit']
        assert a['at']==TIMES[i%4]
        info=torch.load(f,map_location='cpu',weights_only=True)
        p=info['panel']
        ix=p['order'][2*REF:]
        eligible=ix[p['active'][ix]]
        s=merit(p['y'],p['origin'])
        rank=eligible[torch.argsort(-s[eligible],stable=True)[:MAX]]
        x=np.array(a['forks'],float).reshape(-1,8)
        use=np.asarray(a['members'],int).reshape(len(x),tally)[:,j]
        assert np.isin(use,(0,1)).all() and len(eligible)==a['eligible']
        keep=use.astype(bool)
        np.testing.assert_array_equal(np.sort(rank.numpy()),x[keep,0])
        np.testing.assert_array_equal(info['src'].numpy(),x[:,0])
        np.testing.assert_array_equal(p['origin'][info['src']].numpy(),x[:,3])
        if key=='head':
            cat=np.full(len(x),-1)
        else:
            assert a['rules'][j]==rule and tuple(info['flags'])==FLAGS
            cat=classify(info['terminal'].numpy())[0]
        y=x[keep]
        ref=a['reference']
        cost=y[:,4:6].mean(1)
        gain=y[:,6]
        rows.append([ref['length']/REF,ref['variance']/REF,cost.sum()/POP,gain.sum()/POP])
        pairs.extend([[i,r,int(k[0]),int(k[2]),d,g,int(b)] for k,d,g,b in zip(y,cost,gain,cat[keep],strict=True)])
    cube=np.array(rows).reshape(16,4,2,4).mean(2).transpose(1,0,2)
    orig=source['statistics']
    means=np.array(orig['averages'])[:,[0,1,2+j,2+tally+j]]
    np.testing.assert_allclose(cube.mean(1),means[:4],rtol=1.e-9,atol=1.e-11)
    out=diagnose(cube,np.array(pairs),POP)
    np.testing.assert_allclose(out['net'],orig['comparisons']['all'][rule]['net'],atol=1.e-12)
    if key!='head':
        desc=source['desc']['all']['groups'][rule]['end']
        for name,stats in out['parts'].items():
            for var in ('n','d','g'):
                np.testing.assert_allclose(stats[var],desc[name][var],rtol=1.e-9,atol=1.e-10)
    return dict(original=sha(proof),label=rule,start=start,**out)


def run(jobs,root,cohorts):
    assert tuple(cohorts) in (('head','factor'),tuple(DESIGNS))
    hashes=set()
    inputs={k:root/(k+'76formal.json') for k in cohorts}
    pin={tuple(json.loads(f.read_bytes())[a] for a in ('head','receipt','fit','policy','nets','risk','table')) for f in inputs.values()}
    assert len(pin)==1
    rows={k:analyze(jobs,f,k,hashes) for k,f in inputs.items()}
    return dict(same=next(iter(pin)),unique_workers=len(hashes),result=rows)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:]),indent=2,allow_nan=False))
