"""Verify the paired 64k or 72k restart and measure refit cost from iteration logs."""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys

import torch

SEEDS=(70,71)
WIDTH=4096
SIZE=262144
TICKS=160000
BLOCK=32000
TRIALS={
    'two':('SearchGrowplainS70U5000','634aa3e23c6847ffd86af435f74481d8f0fc14e2',(64000,128000)),
    'one':('SearchFrequentplainS70U5000','4eaffd7023ea6617022c63cf9dbe442eed5890fc',(32000,64000,96000,128000))}
LOCK='142f514cdca01d3271ee1d67a32085c57eccc8f361c3a692895a54365c076654'


@dataclass(frozen=True)
class Plan:
    start:int
    stop:int
    at:int
    seeds:tuple
    trials:dict
    lock:str

    @property
    def updates(self):
        return self.stop-self.start

    @property
    def ticks(self):
        return self.updates*32

    @property
    def periods(self):
        assert self.ticks%BLOCK==0
        return self.ticks//BLOCK

    @property
    def shared(self):
        return 'shared'+str(self.start//1000)

    def parent(self,path):
        assert file_hash(path)==self.lock
        data=json.loads(path.read_bytes())
        source=data['growplain'] if self.start==64000 else data
        assert source['age']==self.start and source['at']==self.at
        if self.start==72000:
            assert source['source']=='growplain' and source['entropy_off']==0
        return source


ORIGINAL=Plan(64000,69000,192000,SEEDS,TRIALS,LOCK)
OPEN=Plan(72000,76000,128000,(74,75),{
    'two':('SearchGrowplainS74U4000','ca85061c5b88f49a4369e77dfc3857e8aa1e7bdf',(64000,128000)),
    'one':('SearchRapidplainS74U4000','4174431483afb6dce95d91a58a3f96e4cab4c5c3',(32000,64000,96000,128000))},
    '7b6895a0759926b7cd2d1b0d3e2636d16142ee3f95cf22480c1d145639313fec')


def file_hash(path):
    with path.open('rb') as f:
        h=hashlib.sha256()
        while part:=f.read(1<<21):
            h.update(part)
        return h.hexdigest()


def fingerprint(*values):
    h=hashlib.sha256()
    for tensor in values:
        h.update(tensor.contiguous().numpy().tobytes())
    return h.hexdigest()


def clock(lines,at,updates=5000,start=64000):
    """Time the whole update including refit, relative to 40 nearby non-refit updates."""
    times=[]
    ids=[]
    events=[]
    pending=[]
    for line in lines:
        if 'Learning iteration ' in line:
            number,total=map(int,re.findall(r'Learning iteration (\d+)/(\d+)',line)[0])
            assert total==start+1+updates
            ids.append(number)
        if 'Iteration time:' in line:
            t=float(re.findall(r'Iteration time:\s+(\d+\.\d+)s',line)[0])
            assert math.isfinite(t) and t>0 and len(times)+1==len(ids)
            times.append(t)
        if line.startswith('FLOW_FIT '):
            tick=int(line.split()[1])
            assert not pending and tick==32*(len(times)+1)
            events.append(tick)
            pending=[0,1]
        if line.startswith('FLOW_READY '):
            rank,tick=map(int,line.split()[1:3])
            assert rank in pending and tick==events[-1]==32*(len(times)+1)
            pending.remove(rank)
    assert tuple(events)==tuple(at) and not pending
    assert len(times)==updates and ids==list(range(start+1,start+1+updates))
    rows=[]
    for tick in at:
        i=tick//32-1
        assert not tick%32
        if i==updates-1:
            assert i>=40
            neighbors=list(range(i-40,i))
        else:
            assert 20<=i<updates-20
            neighbors=[j for j in range(i-20,i+21) if j!=i]
        assert len(neighbors)==40 and not any(32*(j+1) in at for j in neighbors)
        ref=[times[j] for j in neighbors]
        base=statistics.median(ref)
        rows.append(dict(at=tick,iteration=ids[i],actual=times[i],base=round(base,3),
                         excess=round(times[i]-base,3)))
    excess=round(sum(r['excess'] for r in rows),3)
    return dict(seconds=round(sum(times),2),ordinary=statistics.median(times),
                events=rows,excess=excess,share=excess/sum(times))


def check_actions(a,seeds=SEEDS):
    assert [r['seed'] for r in a]==list(seeds)
    for r in a:
        assert len(r['before'])==len(r['after'])==len(r['actions'])==32
        for key in ('before','after','actions'):
            assert all(re.fullmatch('[0-9a-f]{64}',x) for x in r[key])
        assert r['after'][:-1]==r['before'][1:] and r['after'][-1]==r['update']
        assert all(l!=u for l,u in zip(r['before'],r['after'],strict=True))


def action_match(a,b,seeds=SEEDS):
    check_actions(a,seeds)
    check_actions(b,seeds)
    out=[]
    for x,y in zip(a,b,strict=True):
        row=dict(seed=x['seed'],same_update=x['update']==y['update'])
        for k in ('before','after','actions'):
            same=[i==j for i,j in zip(x[k],y[k],strict=True)]
            row[k]=dict(same=sum(same),first_difference=None if all(same) else same.index(False)+1)
        out.append(row)
    return out


def tape(s,seed,edges,through,first_q):
    assert s['tick']==through and s['seed']==seed+760000 and s['after']==list(edges)
    u=s['uniforms']
    raw=s['resets']
    n=s['total']
    assert u.dtype==torch.float64 and u.shape==(n,) and raw.shape==(n,2)
    assert raw.dtype==torch.int32 and (u>=0).all() and (u<1).all()
    at=raw[:,0]//WIDTH
    ids=raw[:,1]
    assert torch.equal(raw[:WIDTH,0].long(),torch.arange(WIDTH))
    assert n>WIDTH and at[WIDTH]>0 and at[-1]<=through and torch.all(at[1:]>=at[:-1])
    boundaries=torch.searchsorted(at.contiguous(),torch.tensor(edges,dtype=at.dtype),right=True).tolist()
    assert boundaries==s['reset_offset']
    assert all(0<t<=through for t in edges) and list(edges)==sorted(set(edges))
    tables=s['versions']
    assert torch.equal(first_q,tables[0])
    assert tables.shape==(len(edges)+1,SIZE) and tables.dtype==torch.float64
    assert (tables>=.5/SIZE).all() and ((tables.sum(1)-1).abs()<1.e-10).all()
    assert s['per_version'].shape==tables.shape and s['per_version'].dtype==torch.int64
    for j,(lo,hi) in enumerate(zip([0,*boundaries],[*boundaries,n],strict=True)):
        cdf=tables[j].cumsum(0)
        cdf[-1]=1.
        assert lo<hi or (j==len(edges)>0 and edges[-1]==through and lo==hi==n)
        lookup=torch.searchsorted(cdf,u[lo:hi],right=True)
        assert torch.equal(ids[lo:hi],lookup)
        assert torch.equal(s['per_version'][j],torch.bincount(lookup,minlength=SIZE))
    return u,ids,at,boundaries


def read_run(key,folder,source,plan=ORIGINAL):
    seeds=plan.seeds
    stem,rev,edges=plan.trials[key]
    path=folder/(stem+'.json')
    audit=json.loads(path.read_bytes())
    log=path.with_suffix('.log')
    assert file_hash(log)==audit['log'] and audit['stem']==stem and audit['code']==rev
    assert audit['updates']==plan.updates and audit['age']==plan.stop and audit['ticks']==plan.ticks
    assert audit['start']==audit['parent']==source['actor'] and audit['initial_lr']==source['lr']
    assert audit['arm']=='control' and audit['method']=='growplain' and not audit['solver_faults']
    assert audit['entropy_on']==4000 and audit['entropy_off']==plan.updates-4000
    assert audit['model']['optimizer_steps']==20*(plan.stop+1) and audit['total']['steps']==plan.ticks*2*WIDTH
    assert tuple(v['at'] for v in audit['changes'])==edges
    assert tuple(v['fit']['at'] for v in audit['refresh'])==edges
    assert [v['seed'] for v in audit['ranks']]==list(seeds)
    assert audit['reference']['size']==SIZE and audit['bank']==audit['reference']['bank']
    for k in ('model','risk','table','ratio'):
        assert source[k]==audit['reference'][k]
    prev=source['model']
    for change,r in zip(audit['changes'],audit['refresh'],strict=True):
        assert r['fit']['previous']==prev and r['sha']==change['sha']
        assert r['fit']['seed']==454731+32*(plan.start-54000)+change['at']
        assert change['network']==r['fit']['current']
        prev=change['network']
    check_actions(audit['actions'],seeds)
    timing=clock(log.read_text().splitlines(),edges,plan.updates,plan.start)
    return audit,dict(stem=stem,audit=file_hash(path),log=audit['log'],model=audit['model']['sha'],
                      timing=timing,raw_failures=audit['total']['failed'],starts=sum(audit['total']['draws']))


def record(root,key,audit,j,plan=ORIGINAL):
    stem,_,edges=plan.trials[key]
    seed=plan.seeds[j]
    folder=root/'target20'/'search'/stem
    path=folder/f'control-{seed}.pt'
    prior=folder/f'first-block-{seed}.pt'
    r=audit['ranks'][j]
    assert file_hash(path)==r['record']
    d=torch.load(path,weights_only=True,map_location='cpu')
    assert d['ticks']==plan.ticks and d['material']==r['material'] and d['mode']=='control'
    assert d['initial']==r['initial']==audit['initial'][j]
    assert d['bank']==audit['bank'] and d['seed']==seed==r['seed']
    p,q=d['p'],d['q']
    ratio=(p/q).float()
    assert fingerprint(p,q)==audit['reference']['table']
    assert fingerprint(ratio)==audit['reference']['ratio']
    s=d['draw_summary']
    u,ids,at,offsets=tape(s,seed,edges,plan.ticks,q)
    assert len(u)==r['total_draws']==sum(r['draws'])
    assert offsets==r['versions']==[event['offsets'][j] for event in audit['changes']]
    assert torch.equal(d['first'],ids[:WIDTH])
    stamps=[fingerprint(x) for x in (u[:WIDTH],ids[:WIDTH].long(),ratio[ids[:WIDTH].long()])]
    assert stamps==audit['first'][j] and stamps[:2]==[r['stream'],r['batch0']]
    b=torch.load(prior,weights_only=True,map_location='cpu')
    assert b['ticks']==BLOCK and b['bank']==audit['bank'] and b['seed']==seed
    v,slots,times,_=tape(b['draws'],seed,(),BLOCK,q)
    n=len(v)
    assert n==int((at<=BLOCK).sum()) and n<len(u)
    assert torch.equal(v,u[:n]) and torch.equal(slots,ids[:n]) and torch.equal(times,at[:n])
    assert torch.equal(b['draws']['resets'],s['resets'][:n])
    assert (n==offsets[0])==(key=='one')
    return dict(u=u,ids=ids,at=at,n=n,prior=file_hash(prior),record=r['record'])


def paired(x,y):
    n=min(x['n'],y['n'])
    m=min(len(x['u']),len(y['u']))
    assert m>n>=WIDTH
    assert torch.equal(x['u'][:m],y['u'][:m]) and torch.equal(x['ids'][:n],y['ids'][:n])
    # Compare by draw ordinal, since in general resets need not happen on the same step.
    return dict(common=m,uniform=fingerprint(x['u'][:m]),common_first=n,
                slots=fingerprint(x['ids'][:n]),same_tick=int((x['at'][:n]==y['at'][:n]).sum()),
                sizes=[len(z['u']) for z in (x,y)],prefixes=[z['n'] for z in (x,y)],
                records=[z['record'] for z in (x,y)],blocks=[z['prior'] for z in (x,y)])


def run(root,folder,lock,plan=ORIGINAL):
    source=plan.parent(lock)
    results={}
    audits={}
    for key in plan.trials:
        audits[key],results[key]=read_run(key,folder,source,plan)
    a,b=audits.values()
    for k in ('sim','initial_lr','bank','initial','first','reference','entropy_on','entropy_off'):
        assert a[k]==b[k],k
    actions=action_match(a['actions'],b['actions'],plan.seeds)
    ranks=[]
    for j,s in enumerate(plan.seeds):
        assert a['ranks'][j]['material']==b['ranks'][j]['material']
        row=paired(*(record(root,key,d,j,plan) for key,d in audits.items()))
        ranks.append(dict(row,seed=s))
    assert ranks[0]['uniform']!=ranks[1]['uniform']
    for i,info in enumerate(results.values()):
        assert sum(r['sizes'][i] for r in ranks)==info['starts']
    cost=results['one']['timing']['excess']-results['two']['timing']['excess']
    return dict(source=plan.lock,actor=source['actor'],table=source['table'],bank=a['bank'],order=list(plan.trials),
                actions=actions,ranks=ranks,results=results,excess_change=round(cost,3))


if __name__=='__main__':
    torch.set_num_threads(4)
    assert len(sys.argv)==3 or sys.argv[3:]==['--open72']
    plan=OPEN if len(sys.argv)==4 else ORIGINAL
    print(json.dumps(run(Path(sys.argv[1]),Path('.'),Path(sys.argv[2]),plan),allow_nan=False,indent=2))
