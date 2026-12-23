"""Evaluate the four continuations at 59k using the same task, seed and lane assignments."""
from itertools import combinations
import json
from pathlib import Path
import sys
import numpy as np
import torch

from cool_release import location
from cool_state import MATCH_ENTROPY
from cool_suite import source as restart
from five_banks import BANKS
from fixed_five import verify
from flat_source import TABLE
from grow_source import PARENTS
from grow_suite import matched,source as extended
from grow_transfer import lookup
from long_panel import indicators
from match_stream import RUNS,RISK,FLAT
from score_bands import sample
from state_risk import digest

ORDER=tuple(RUNS)
EFFECTS={'closed':(1,0,-1,0),'open':(0,1,0,-1),'interaction':(1,-1,-1,1),
         'cool_risk':(1,-1,0,0),'cool_flat':(0,0,1,-1)}
OUTCOMES=('clean','safety','timeout')


def job(root,host,name,seed):
    assert host=='original' and seed in BANKS and name in (*FLAT,'lagclose59')
    kind=name[:-2]
    folder=root/'fiveBanks'/str(seed)
    assert digest(folder/'bank.pt')==BANKS[seed]
    assert not any((folder/(name+t)).exists() for t in ('.json','-summary.json'))
    path,v=restart(root,kind)
    if name=='lagclose59':
        from lag_build import PRIOR
        assert v['stem']=='SearchLagcloseS68U1000' and v['table']==PRIOR['table']
    else:
        assert v['stem']==RUNS[name] and v['table']==TABLE
    assert v['age']==59000
    return folder,path,v['sha'],v['log'],BANKS[seed]


def effects(panel,slots,reps=5000):
    assert set(panel)==set(ORDER) and reps>=100
    totals={}
    data=[]
    for name in ORDER:
        y,t=panel[name]
        assert y.shape==slots.shape
        row=indicators(y,t)
        totals[name]={k:int(v.sum()) for k,v in row.items()}
        # Orient both types of failure so a reduction contributes positively.
        data.append(np.stack([row[k].astype(float)*(1 if k=='clean' else -1) for k in OUTCOMES],axis=-1))
    signs=np.array(list(EFFECTS.values()),dtype=np.float64)
    raw=np.stack(data)
    diff=np.tensordot(signs,raw,axes=1).transpose(1,2,3,0,4)
    assert np.array_equal(diff[...,0],diff[...,1]+diff[...,2])
    assert np.array_equal(diff[...,2,:],diff[...,0,:]-diff[...,1,:])
    assert np.array_equal(diff[...,2,:],diff[...,3,:]-diff[...,4,:])
    point=diff.mean(axis=(0,1,2))*100.
    samples=sample(diff.reshape(*slots.shape,-1),slots,reps).reshape(reps,len(EFFECTS),len(OUTCOMES))*100.
    assert np.allclose(samples[:,2],samples[:,0]-samples[:,1],rtol=0,atol=1.e-9)
    width=float(np.quantile(np.abs(samples[:,:3,0]-point[:3,0]).max(axis=1),.95))
    result={}
    for i,(key,weights) in enumerate(EFFECTS.items()):
        out={}
        for j,label in enumerate(OUTCOMES):
            x=diff[...,i,j]
            count=int(x.sum())
            assert count==(1 if j==0 else -1)*sum(w*totals[m][label] for m,w in zip(ORDER,weights,strict=True))
            z=point[i,j]
            detail=dict(net=count,by_task=x.sum((0,2)).astype(int).tolist(),by_bank=x.sum((1,2)).astype(int).tolist(),
                        pp=float(z),interval=np.quantile(samples[:,i,j],[.025,.975]).tolist())
            if j==0:
                if i<3:
                    detail['joint']=[float(z-width),float(z+width)]
                if key!='interaction':
                    detail.update(wins=int((x==1).sum()),losses=int((x==-1).sum()))
                    assert count==detail['wins']-detail['losses']
            out[label]=detail
        result[key]=out
    return dict(counts=totals,comparisons=result,bootstrap=reps,joint=list(EFFECTS)[:3])


def training(records):
    origin=PARENTS['growplain']
    summaries={}
    for name,tag in RUNS.items():
        r=records[name]
        assert r['age']==59000 and r['stem']==tag and r['solver_faults']==0
        assert len(r['initial'])==len(r['actions'])==len(r['first'])==2
        assert all(len(v)==3 for v in r['first'])
        if name=='growplain59':
            assert r['entropy_on']==1000 and r['entropy_off']==0 and r['changes']==[]
            assert r['ticks']==32000 and r['parent']==origin['actor']
            tab=origin['table']
            entropy=.006
        else:
            assert r['start']==origin['actor'] and r['initial_lr']==origin['lr'] and r['updates']==1000
            tab=r['table']
            assert tab==r['reference']['table']==(TABLE if name in FLAT else origin['table'])
            assert r['reference']['model']==origin['model'] and r['reference']['risk']==origin['risk']
            if name in FLAT:
                assert r['reference']['donor_table']==origin['table'] and r['reference']['global_mass']==0.
            entropy=r['entropy']
            assert entropy==MATCH_ENTROPY.get(name[:-2],0.)
        summaries[name]=dict(table=tab,entropy=entropy)
    pairs={}
    for x,y in combinations(ORDER,2):
        a,b=records[x],records[y]
        same=(x in RISK)==(y in RISK)
        assert [v[0] for v in a['first']]==[v[0] for v in b['first']]
        assert (a['first']==b['first'])==same and (a['initial']==b['initial'])==same
        rows=[]
        for j,(u,v) in enumerate(zip(a['actions'],b['actions'],strict=True)):
            assert u['seed']==v['seed']==68+j
            row=dict(seed=68+j,update=u['update']==v['update'])
            for k in ('before','after','actions'):
                assert len(u[k])==len(v[k])==32
                row[k]=[i for i in range(32) if u[k][i]!=v[k][i]]
            rows.append(row)
        pairs[x+'_vs_'+y]=dict(same_table=same,actions=rows)
    return dict(start=origin['actor'],initial_lr=origin['lr'],cells=summaries,first=pairs)


def run(root):
    sources={m:(extended(root,m) if m=='growplain59' else restart(root,m[:-2])) for m in ORDER}
    records={m:json.loads((location(root,m[:-2])/'training.json').read_bytes()) for m in ORDER if m!='growplain59'}
    _,records['growplain59']=lookup(root,'growplain',59000)
    aligned=training(records)
    report,panel,slots=matched(root,sources,59000)
    stats=effects(panel,slots)
    for m,c in stats['counts'].items():
        assert c['clean']==report['totals'][m]['success'] and report['totals'][m]['sha']==records[m]['model']['sha']
    checks={}
    for f,names in [('cool65reclose.json',RISK),('grow59.json',('growplain59',))]:
        base=json.loads(Path(f).read_bytes())
        assert verify(base)==verify(report)
        for m in names:
            assert base['training'][m]==report['training'][m] and base['totals'][m]==report['totals'][m]
            for a,b in zip(report['records'],base['records'],strict=True):
                for k in ('models','logs'):
                    assert a[k][m]==b[k][m]
        checks[f]=digest(Path(f))
    return dict(**report,**stats,setup=aligned,checks=checks)


if __name__=='__main__':
    torch.set_num_threads(2)
    root=Path(sys.argv[1])
    if len(sys.argv)==5:
        print(*job(root,sys.argv[2],sys.argv[3],int(sys.argv[4])))
    else:
        assert len(sys.argv)==2
        print(json.dumps(run(root),indent=2,allow_nan=False))
