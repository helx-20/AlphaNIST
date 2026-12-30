"""Recompute the four-rollout data audit, count selected failures and verify optimizer closure."""
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import torch

from flow_proof import verify
from global_audit import reference
from grow_source import PARENTS,check_law,parent_risk
from wpick_state import BANK,SEEDS,UPDATES,PILOT,trace,cut,verified
from light_report import checkpoint,STEPS
from pool_catalog import check,score_table
from ast import literal_eval
from wpick_state import METHODS,ident,stream_match,rollout
from wpick_replay import replay
from flow_paths import schedule
from search_trial import Trial
from state_risk import digest,load
from target_training import fingerprint


def first_draws(record,entry):
    d=record['draw_summary']
    p=record['p']
    q=d['versions'][0]
    check_law(entry,p,q,(p/q).float())
    u=d['uniforms'][:4096]
    cdf=q.cumsum(0)
    cdf[-1]=1.
    ids=torch.searchsorted(cdf,u,right=True)
    assert torch.equal(ids,record['first']) and torch.equal(q,record['q'])
    assert torch.equal(d['resets'][:4096,1],ids)
    return [fingerprint([v]) for v in (u,ids,(p/q).float()[ids])]


def run(root,tag,n):
    name="growplain"
    entry=PARENTS[name]
    tr=Trial(name,80,n)
    age=84000+n
    assert tr.stem==ident(tag,age)[0]
    log=Path(tr.stem+'.log')
    pilot=None
    if n==UPDATES:
        path=Path(Trial(name,80,PILOT).stem+'.json')
        pilot=json.loads(path.read_bytes())
        assert pilot['log']==digest(path.with_suffix('.log'))
    raw=log.read_bytes()
    data=trace(cut(raw,age),tag,age,pilot)
    lines=raw.decode().splitlines()
    assert not any(s.startswith(('SOLVER_FAULT','Traceback','RuntimeError','AssertionError')) for s in lines)
    start,other=[Path(s.split()[1]) for s in lines if s.startswith('CONTINUE ')]
    assert start==other and digest(start)==entry['actor']
    assert checkpoint(start,31000,.006)['optimizer_steps']==1680020
    end=verified(log,age)
    model=checkpoint(end,age-53000,.006)
    opt=load(end)['optimizer_state_dict']
    assert [g['lr'] for g in opt['param_groups']]==[data['lr']]
    assert all(torch.isfinite(t).all() for v in opt['state'].values() for t in v.values() if torch.is_tensor(t))
    bank=check(root,BANK)
    ref,_=reference(root,bank)
    origin=parent_risk(root,name,ref['sha'])
    risk=origin['scores']
    p,q=score_table(bank['cells'],risk)
    check_law(name,p,q,(p/q).float())
    task=bank['cells']%5
    ref.update(model=entry['model'],risk=entry['risk'],table=entry['table'],ratio=entry['ratio'],
               mean_score=[float(risk[task==t].mean()) for t in range(5)],
               q=np.bincount(task.numpy(),weights=q.numpy()).tolist(),min_ratio=float((p/q).min()),
               max_ratio=float((p/q).max()),expected_reset_ess=float(1/(p*p/q).sum()))
    folder=tr.folder(root/'target20')
    paths,changes=verify(root,tr,lines,bank,ref,len(schedule(n)),resume=origin)
    for a,b in zip(changes,data['changes'],strict=True):
        assert a['sha']==b['sha'] and a['fit']['current']==b['network']
        assert a['fit']['at']==b['at'] and a['fit']['seed']==454731+960000+b['at']
    ranks=[]
    selected=np.zeros((n,2,5),np.int64)
    for j,s in enumerate(SEEDS):
        files=[folder/k for k in (f'control-{s}.pt',f'pool-{s}.pt',f'coverage-control-{s}.pt',f'groups-{j}.pt')]
        record,tape,bill,book=[load(pth) for pth in files]
        assert data['first'][j]==first_draws(record,name)
        assert book['method']==METHODS[tag]
        assert record['seed']==s and record['ticks']==128*n and record['bank']==BANK
        assert record['material']==bank['materials'][j]['material'] and record['initial']==data['initial'][j]
        assert record['proposal']==dict(reference=ref['sha'],model=entry['model'],risk=entry['risk'],global_mass=.5)
        assert torch.equal(record['slots']['cells'],bank['cells']) and record['support_changes']==0
        assert record['max_score_change']<=1.e-4
        steps=n*128
        end=[r.split(' ',5) for r in lines if r.startswith(f'TARGET_END control {s} ')]
        evt,=end
        assert int(evt[3])==steps and int(evt[4])==record['draw_summary']['total']
        assert literal_eval(evt[-1])==record['slots']['counts'].sum((0,1)).tolist()
        row,used=replay(record,tape,bill,book,risk.numpy(),dict(paths,seed=s))
        selected+=used
        if pilot is not None:
            row['pilot_physical_match']={k:row[k]==pilot['ranks'][j][k] for k in ('initial_pool','initial_selected')}
        emitted=[r.split(' ',3) for r in lines if r.startswith(f'SEARCH_TRACE {s} ')]
        assert [int(r[2]) for r in emitted]==list(range(200,4*n,200))+[4*n]
        for r in emitted:
            k,z,*rest=literal_eval(r[-1])
            assert k==int(r[2])*32*4096 and 0<=z<=k and rest==[0,0,0.]
        row.update(seed=s,physical_ticks=steps,hashes={p.name:digest(p) for p in files})
        ranks.append(row)
        del record,tape,bill,book
    count=np.sum([r['by_task'] for r in ranks],axis=0)
    steps,done,failed,safety=map(int,count.sum(0))
    totals,=[literal_eval(s.split(' ',2)[2]) for s in lines if s.startswith('TRAIN_END ')]
    assert steps==4*n*STEPS and done==totals[1] and 0<=totals[3]+failed-done<=safety<=failed
    assert selected.sum()==n*STEPS
    if n==UPDATES:
        a=np.asarray(data['training'])
        assert np.array_equal(count,np.column_stack((a[:,0],a[:,1],a[:,1]-a[:,2],a[:,3])))
        for key in ('RISK_DRAWS','RISK_TRACE'):
            blocks=[literal_eval(v.split(' ',2)[2]) for v in lines if v.startswith(key+' ')]
            assert len(blocks)==n//100
            for i,block in enumerate(blocks):
                x=selected[100*i:100*(i+1)]
                if key=='RISK_DRAWS':
                    assert np.array_equal(block,5*np.stack([x.sum((0,1)),x[:,1].sum(0)],1))
                else:
                    assert np.array_equal(np.array(block)[:,0],x[:,1].sum(1))
    info=dict(steps=steps,completed=done,failed=failed,safety=safety,timeout=failed-safety,
              selected=int(selected.sum()),selected_failures=int(selected[:,1].sum()),by_task=count.tolist(),
              selected_by_task=selected.sum(0).tolist())
    data.update(start=entry['actor'],updates=n,initial_lr=entry['lr'],prefix=data['log'],log=digest(log),
                reference=ref,total=info,ranks=ranks,refresh=changes,model=model)
    if pilot is not None:
        data['pilot_action_changes']=stream_match(data['actions'],pilot['actions'])
    base=Path('SearchGrowplainS80U4000.json')
    other=Path(f'MixedGrowplainS80U{n}.json')
    assert digest(base)=='b1646cf7bb4a9818c729067b4ccab0eed4a87a998f870ec09de8dac4b234a095'
    assert digest(other)=={36:'6316fda48f1f51e91a71cf1b94d0815640cf30fba59f1bb8dd2ad3ef91ba715f',
                            2000:'57fba2c25da2e10436cdaff4a9be39ef3b58a3a88ce26b29240ab7fc18ac27ba'}[n]
    for label,p in [('P',base),('R',other)]:
        source=json.loads(p.read_bytes())
        for k in ('parent','initial','first','reference','start','sim','initial_lr','bank'):
            assert data[k]==source[k],k
        assert source['solver_faults']==0 and source['model']['sha']!=model['sha']
        data['versus_'+label]=dict(sha=digest(p),actions=stream_match(data['actions'],source['actions'],label=='R'))
        if label=='R':
            data['versus_R']['initial_pool_match']=[r['initial_pool']==l['initial_pool'] for r,l in zip(ranks,source['ranks'],strict=True)]
            assert source['total']['selected']==info['selected'] and source['total']['steps']==info['steps']
    return data


if __name__=='__main__':
    root,tag,n=sys.argv[1:]
    assert tag=='wpick' and int(n) in (36,2000)
    torch.set_num_threads(4)
    print(json.dumps(run(Path(root),tag,int(n)),allow_nan=False,indent=2,sort_keys=True))
