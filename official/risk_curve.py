"""Compare nested fits on identical diagnostic slots with paired bootstrap draws."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from state_risk import load, digest, Risk, features
from slot_interval import resample, report
from five import TASKS


def selection(summary):
    first={int(i):v for i,v in summary['first_epoch_ce'].items()}
    curve=summary['valid_ce']
    width=max(first)
    assert first[width]==curve[0]
    values={**first,**{i*width:v for i,v in enumerate(curve,1)}}
    best=summary['best_update']
    assert values[best]==min(values.values())
    return dict(best_update=best,best_ce=values[best],epoch_end_ce=curve)


def contrast(a,b):
    # Same random seed, same task and slot order for both score vectors.
    np.testing.assert_array_equal(a[:,:2],b[:,:2])
    diff=1e4*(b[:,2]/b[:,3]-a[:,2]/a[:,3])
    return dict(change=float(diff[0]),interval=np.percentile(diff[1:],[2.5,97.5]).tolist())


@torch.no_grad()
def analyze(prefix,reference=None,reps=5000):
    data=load(prefix.with_suffix('.pt'))
    s=data['summary']
    if reference is not None:
        assert s['sha']==reference['sha'] and s['banks'][:len(reference['banks'])]==reference['banks']
    net=Risk()
    net.load_state_dict(data['model'])
    net.eval()
    folder=prefix.with_name(prefix.name+'-diag')
    index=json.loads((folder/'index.json').read_text())
    assert index['bank']==s['banks'][2]==digest(folder/'bank.pt')
    rows=[]
    for row in index['trials']:
        d=load(folder/f"batch-{row['seed']}.pt")
        assert row==d['row'] and row['sha']==s['sha'] and not row['excluded']
        i=d['offsets'][:-1]
        m=d['mesh'][i]
        x=features(d['policy'][i],d['tables'],m,d['poses'][i])
        p=net(x).softmax(1)[:,1]
        rows.append(torch.stack([v.double() for v in (torch.tensor(row['slots']),d['failed'],d['offsets'].diff(),m,p)]))
    matrix=torch.cat(rows,1).numpy()
    slots,y,length,mesh,score=matrix
    assert len(y)==20480 and int(y.sum())==s['diagnostic']['start']['fail']
    rng=np.random.default_rng(731)
    draws={}
    for name,idx in zip(TASKS,(6,14,13,8,19),strict=True):
        mask=mesh==idx
        assert mask.sum()==4096
        _,draws[name]=resample(slots[mask],score[mask],y[mask],length[mask],rng,reps)
    draws['all']=sum(draws.values())
    draws['nongear']=sum(draws[k] for k in TASKS[1:])
    return s,matrix[:4],draws


def curve(prefixes):
    results={}
    comparisons={}
    previous=None
    samples={}
    for prefix in prefixes:
        s,meta,draws=analyze(prefix,previous)
        if previous is not None:
            np.testing.assert_array_equal(meta,base)
        else:
            base=meta
        name=prefix.name
        assert name not in results
        results[name]=dict(**selection(s),classifier=digest(prefix.with_suffix('.pt')),
                           auc={k:s['diagnostic'][k]['auc'] for k in ('start','step20','step40','all')},
                           yield_per_10k={k:report(v) for k,v in draws.items()})
        for key,other in samples.items():
            comparisons[name+'_minus_'+key]={k:contrast(other[k],v) for k,v in draws.items()}
        samples[name]=draws
        previous=s
    return dict(results=results,paired_yield=comparisons)


if __name__=='__main__':
    torch.set_num_threads(4)
    print(json.dumps(curve(list(map(Path,sys.argv[1:]))),indent=2,allow_nan=False))
