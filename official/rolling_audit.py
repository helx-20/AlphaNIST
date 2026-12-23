"""CPU replay of the two rolling fits and reset laws. Use the isolated rolling_build tree."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from rolling_fit import train
from rolling_samples import crosscheck,schedule,N
from rolling_law import snapshot,first_after
from refresh_fit import samples,signature
from risk_bands import reference as band_reference
from risk_coverage import FIELDS
from search_trial import Trial,START,SAFETY
from state_risk import digest,load
from slot_prior import reference as prior_reference


def match_ppo(batch,coverage,cohort,n=N):
    assert tuple(coverage['fields'])==FIELDS and coverage['n']==n and coverage['loss']
    assert coverage['ticks']>=cohort.at
    rows=coverage['rows']
    born=rows[:,1].long()//n
    rows=rows[(born>=cohort.start)&(born<cohort.stop)]
    m=batch['meta']
    f=m[m[:,5]!=0]
    assert torch.equal(rows[:,:3],f[:,:3].double())
    assert torch.equal(rows[:,3],(f[:,5]==1).double())
    assert torch.equal(rows[:,4],f[:,6].contiguous().view(torch.float32).double())
    assert (rows[:,5]>0).all()
    return dict(failures=len(f),safety=int(rows[:,3].sum()),timeout=int((rows[:,3]==0).sum()))


def tv(cells,left,right):
    """Conditional TV in each task. The unconditional TV is the equal-task mean."""
    assert len(cells)==len(left)==len(right)
    for q in (left,right):
        assert (q>0).all()
        np.testing.assert_allclose(np.bincount(cells%5,q),.2,rtol=0.,atol=1.e-12)
    task=np.bincount(cells%5,np.abs(left-right))/.4
    assert np.isclose(task.mean(),np.abs(left-right).sum()/2)
    return task.tolist()


def boundary(cells,draw,version,previous):
    t=version['first']
    k=draw['boundaries'].index(t)
    assert k>0 and t==first_after(version['at'])
    raw=draw['rows']
    age0=raw[:,0]-raw[:,3]
    crossing=(age0<t)&(raw[:,0]>t)
    old,new=draw['laws'][k-1:k+1]
    p=draw['laws'][0]
    before=(p/old).float()
    after=(p/new).float()
    for mask,ratio in ((crossing,before),(age0==t-1,before),(age0==t,after)):
        data=raw[mask]
        assert torch.equal(data[:,5],ratio[data[:,2].long()].contiguous().view(torch.int32))
    i=raw[crossing,2].long()
    switched=version['groups']!=previous['groups']
    return dict(first=t,before_starts=int((age0==t-1).sum()),at_starts=int((age0==t).sum()),
                crossing=len(i),crossing_different=int((before[i]!=after[i]).sum()),
                changed=torch.bincount(cells[switched].long()%5,minlength=5).tolist())


def law_effects(cells,draw):
    """Reconstruct the same delayed history and vary only the prior at each refresh."""
    from online_starts import options
    assert options('rolling')==options('weaklong')==(.5,900*32)
    assert draw['proposal']=='rolling' and draw['half']==900*32 and draw['mix']==.5
    info=draw['band_info']
    versions=[info,*info['versions']]
    starts=draw['boundaries']
    assert starts==[0,*[1600*j+350 for j in range(1,len(starts))]]
    assert len(versions)==3
    for v in versions[1:]:
        assert v['first']==first_after(v['at']) and v['first'] in starts
    end,_,slot,length,result,_,_=draw['rows'].numpy().T
    k=len(cells)
    cohort=(end-length)//1600
    assert (cohort>=0).all() and (result[cohort<len(starts)-1]>0).all()
    c=cells.numpy().astype(np.int64)
    flat=cohort*k+slot
    size=(int(cohort.max())+1)*k
    assert len(starts)-1<=size//k
    raw=np.stack([np.bincount(flat,x,minlength=size).reshape(-1,k)
                  for x in (length,None,result>1)],-1)
    history=np.zeros((k,3),np.float64)
    windows=[[],[],[]]
    for j,first in enumerate(starts[1:],1):
        history*=2.**(-50/900)
        history+=raw[j-1]
        model=sum(v['first']<=first for v in versions[1:])
        def fixed(v):
            return band_reference(c,history,'rolling',dict(versions=[],groups=v['groups'],
                                  probabilities=v['probabilities']),refresh=j)
        q=fixed(versions[model])
        np.testing.assert_allclose(q,draw['laws'][j].numpy(),rtol=1.e-12,atol=1.e-15)
        weak=prior_reference(c,history,'weaklong')
        initial=q if model==0 else fixed(info)
        prev=initial if model<2 else fixed(versions[1])
        windows[model].append(dict(first=first,weaklong=tv(c,q,weak),
                                   initial=tv(c,q,initial),previous=tv(c,q,prev)))
    out=[]
    for i,items in enumerate(windows):
        if not items:
            assert i==0 and starts[1]==versions[1]['first']
            continue
        result=dict(version=i,windows=len(items),first=items[0],last=items[-1]['first'])
        for key in ('weaklong','initial','previous'):
            result[key]=np.mean([x[key] for x in items],0).tolist()
        if i:
            result['switch']=boundary(cells,draw,versions[i],versions[i-1])
            change=versions[i]['groups']!=versions[0]['groups']
            result['changed_vs_initial']=torch.bincount(cells[change].long()%5,minlength=5).tolist()
        out.append(result)
    return out


def replay(root,trial,count=2,final=True):
    assert trial.name=='rolling' and count in (1,2) and (not final or count==2)
    d=trial.folder(root)
    path=root.parent/'rollouts/StableEqual20.pt'
    assert digest(path)==SAFETY
    old=load(path)['model']
    states=[signature(old)]
    records=[]
    log=Path(trial.stem+'.log')
    lines=log.read_text().splitlines()
    cohorts=schedule(trial.updates)
    events=[f'ROLLING_START {r} {states[0]} {cohorts[0].at} {cohorts[1].at}' for r in range(2)]
    draws=[]
    if final:
        proof=Path(trial.stem+'.json')
        rec=json.loads(proof.read_bytes())
        assert rec['log']==digest(log) and rec['stem']==trial.stem
        assert rec['solver_faults']==0 and rec['start']==START and rec['arm']=='control'
        assert rec['total']['steps']==trial.updates*2*32*N and rec['entropy']==.006
        assert rec['half_life_updates']==900 and rec['slot_prior']==8 and rec['stratum_prior']==32
        assert rec['rank_by']=='any' and rec['proposal_mix']==.5
        adv=Path(f'advantageRolling66U{trial.updates}.json')
        check=json.loads(adv.read_bytes())
        assert check['proof']==digest(proof) and check['model']==rec['model']['sha']
        for rank,seed in enumerate(trial.seeds):
            path=d/f'control-{seed}.pt'
            assert digest(path)==rec['ranks'][rank]['record']
            draw=load(path)['draw_summary']
            assert len(draw['band_info']['versions'])==2
            draws.append(draw)
    for j,cohort in enumerate(cohorts[:count]):
        tick=cohort.at
        files=samples(d,tick)
        dest=d/f'risk-{tick}.pt'
        saved=load(dest)
        stats=saved['summary']
        assert stats==json.loads(dest.with_suffix('.json').read_bytes())
        assert stats['previous']==states[-1] and stats['at']==tick
        assert 1<=stats['threads']<=16
        torch.set_num_threads(stats['threads'])
        replayed=train(old,files,cohort)
        assert replayed['summary']==stats
        assert signature(saved['model'])==stats['current']==signature(replayed['model'])
        states.append(stats['current'])
        checks=[]
        ready=[]
        sha=digest(dest)
        for rank,seed in enumerate(trial.seeds):
            cells=load(d/f'catalog-{seed}.pt')['cells']
            data=load(files[rank])
            source=d/f'ledger-{tick}-{rank}.pt'
            raw=load(source)
            n=crosscheck(data,cohort,raw,cells)
            assert n==len(raw)
            events.append(f'ROLLING_CHECK {rank} {tick} {n} {digest(source)}')
            item=dict(rank=rank,ledger=digest(source),episodes=n)
            if final:
                draw=draws[rank]
                rows=draw['rows']
                born=rows[:,0]-rows[:,3]
                assert torch.equal(raw,rows[(born>=cohort.start)&(born<cohort.stop)])
                proof_path=d/f'coverage-control-{seed}.pt'
                assert digest(proof_path)==rec['ranks'][rank]['coverage']
                item.update(match_ppo(data,load(proof_path),cohort))
                info=draw['band_info']
                version=info['versions'][j]
                current=snapshot(saved['model'],tick,cells,info['features'])
                assert current.keys()==version.keys()
                for key,value in current.items():
                    if torch.is_tensor(value):
                        assert torch.equal(value,version[key])
                    else:
                        assert value==version[key]
                ready.append(f"ROLLING_READY {rank} {tick} {states[-1]} {sha} {version['first']} {version['group_sha']}")
            checks.append(item)
        events.extend([f'ROLLING_FIT {tick}',*ready])
        records.append(dict(fit=stats,sha=sha,checks=checks))
        old=saved['model']
    assert len(set(states))==count+1
    out=dict(stem=trial.stem,fits=records)
    if final:
        events.extend(f'ROLLING_DONE {r} {states[1]} {states[2]}' for r in range(2))
        observed=[s for s in lines if s.startswith('ROLLING_')]
        assert sorted(observed)==sorted(events)
        assert [v.split()[0] for v in observed]==[s.split()[0] for s in events]
        out.update(proof=digest(proof),advantage=digest(adv),model=rec['model']['sha'],total=rec['total'],
                   effects=[law_effects(load(d/f'catalog-{seed}.pt')['cells'],draw)
                            for seed,draw in zip(trial.seeds,draws,strict=True)])
    return out


if __name__=='__main__':
    trial=Trial('rolling',66,int(sys.argv[2]))
    assert len(sys.argv)==4 and sys.argv[3] in ('1','2','final')
    i=int(sys.argv[3]) if sys.argv[3]!='final' else 2
    print(json.dumps(replay(Path(sys.argv[1]),trial,i,sys.argv[3]=='final'),allow_nan=False,indent=2))
