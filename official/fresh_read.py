"""Use immutable per-rank online logs. No training writes or evaluation-bank inputs."""
from pathlib import Path
import json,sys
import torch
import numpy as np
from fresh_mass import GROUP,KIND,STAT,partition,check_law,classes,sample,table,offered
from dense_bag import tally,signature,N
from history_fit import MILD,CELL
from dense_exposure import FIELDS,WIDTH,BANK,HISTORY,PARENT,checked,failed_rows,digest
from return_reuse import eligible

CODES=('P','M','MR')
TICKS=128000
HALF=TICKS//2
LAST=TICKS-350


def setup(root):
    counts=np.zeros((N,2),np.int64)
    for a,h in HISTORY.items():
        p=Path(f'reachgrowplain{a}.json')
        assert digest(p)==h
        r=json.loads(p.read_bytes())
        assert r['bank']==BANK and r['source']=='growplain' and r['age']==a*1000
        for seed,x in zip(r['seeds'],r['records'],strict=True):
            log=checked(root/r['job']/f'control-{seed}.pt',x)
            assert log['bank']==BANK and log['seed']==seed
            s=log['slots']
            assert list(s['fields'])[:4]==['steps','completed','failed','safety']
            cells=s['cells'].numpy()
            assert signature(cells)==CELL
            counts+=s['counts'][1,:,1:3].numpy()
    task=cells.astype(np.int64)%5
    n,f=counts.T
    assert n.sum()==35728420 and f.sum()==979615 and n.min()>=2
    m=tally(task,n,f,1)
    assert signature(m)==MILD
    group=partition(n,f,m)
    assert np.bincount(group)[[0,5]].tolist()==[104964,73]
    assert (m>1).sum()==146845
    return task,group,m,.2/np.bincount(task)[task]


def name(k,code):
    assert k in (88,92,96,100)
    s=80+(k-88)//2
    names=('Search','Mildbag','Backmild') if k==88 else ('Search','Stayfresh','Stayback')
    return names[CODES.index(code)]+f'GrowplainS{s}U4000',s


def receipts(k,code):
    inputs={}
    prev=PARENT
    for age in range(88,k+1,4):
        stem,s=name(age,code)
        p=Path(stem+'.json')
        inputs[p.name]=digest(p)
        d=json.loads(p.read_bytes())
        assert d['method']=='growplain' and d['arm']=='control' and d['parent']==prev
        assert d['stem']==stem and d['age']==age*1000 and d['bank']==BANK
        assert d['solver_faults']==d['entropy_off']==0 and d['entropy_on']==4000
        assert d['updates']==4000 and d['ticks']==TICKS and d['total']['steps']==TICKS*2*WIDTH
        assert [r['seed'] for r in d['ranks']]==[s,s+1]
        assert all(('recovery' in r)==(code=='MR') for r in d['ranks'])
        prev=d['model']['sha']
    return d,inputs


def controls(folder,record):
    seed=record['seed']
    control=checked(folder/f'control-{seed}.pt',record['record'])
    s=control['slots']
    assert control['seed']==seed and control['ticks']==TICKS and control['bank']==BANK
    assert signature(s['cells'].numpy())==CELL and not s['counts'][[0,2]].any()
    assert list(s['fields'])[:4]==['steps','completed','failed','safety']
    b=control['draw_summary']
    assert b['after']==[HALF,TICKS] and b['seed']==seed+760000 and b['tick']==TICKS
    reset=b['resets'].numpy().astype(np.int64)
    key,slot=reset.T
    assert key.dtype==np.int64 and np.array_equal(key[:WIDTH],np.arange(WIDTH))
    assert len(slot)==WIDTH+record['completed'] and np.all(key[1:]>key[:-1])
    t=key//WIDTH
    assert t.max()<=TICKS
    q=b['versions'].numpy()
    check_law(t,slot,q,b['per_version'].numpy(),b['reset_offset'],HALF,TICKS)
    return control,reset,np.bincount(t,minlength=TICKS+1)[:LAST+1]


def one(folder,row,log,data,task,group,m,base,all_at,code,sink=None):
    seed=row['seed']
    tape=checked(folder/f'pool-{seed}.pt',row['tape'])
    info=checked(folder/f'coverage-control-{seed}.pt',row['coverage'])
    assert tape['bank']==BANK and tape['seed']==seed
    assert list(info['fields'])==FIELDS and info['loss'] and info['ticks']==TICKS and info['n']==WIDTH
    recorded=info['rows'].numpy()
    assert len(recorded)==row['raw_failures']==row['unique_failed_starts']
    key,slot=data.T
    t=key//WIDTH
    n=int(np.searchsorted(t,LAST,'right'))
    anchors=np.zeros(len(data),dtype=np.int64)
    available=np.zeros(n,bool)
    assert ('recovery' in tape)==(code=='MR')
    if code=='MR':
        marks=tape['recovery']['rows'].numpy()
        anchors[WIDTH:]=marks[:,1]
        obs=eligible(data,recorded,marks,WIDTH,TICKS,task,seed)
        a=row['recovery']
        assert obs['events']==a['events'] and obs['writes']+obs['short']==a['slots_written']
        assert obs['played']==a['played'] and obs['unplayed']==a['last_unplayed']
        assert obs['offered_all']==sum(sum(v) for v in a['starts'][2:])
        who=offered(data,obs,WIDTH,TICKS)
        available[who]=True
        assert np.array_equal(anchors[who]>0,obs['coins'])
    d=failed_rows(recorded,data,anchors)
    starts=recorded[:,1].astype(np.int64)
    j=np.searchsorted(key,starts)
    assert np.array_equal(starts,key[j])
    assert len(np.unique(j))==len(j) and d['end'].max()<TICKS*WIDTH
    count=log['slots']['counts'][1].numpy()
    assert np.array_equal(np.bincount(slot[j],minlength=N),count[:,2])
    assert np.array_equal(np.bincount(slot[j],weights=d['safety'],minlength=N),count[:,3])
    assert d['safety'].sum()==row['safety'] and count[:,0].sum()==row['steps']==TICKS*WIDTH
    q=log['draw_summary']['versions'].numpy()
    wanted=base if code=='P' else base*m/2
    actual=wanted[slot[j]]/q[(t[j]>HALF).astype(np.int8),slot[j]]
    np.testing.assert_array_equal(d['raw'],actual.astype(np.float32))
    last=np.full(WIDTH,-1,np.int64)
    np.maximum.at(last,key%WIDTH,np.arange(len(key)))
    assert np.all(last>=n) and np.all(last<len(key))
    take=(j<n)&(d['prior']==0)
    y=np.zeros(n,np.int8)
    y[j[take]]=classes(d['safety'][take],d['length'][take])
    w=sample(base,q,t[:n],slot[:n],available,anchors[:n]>0,HALF)
    rates=table(task,group,slot[:n],t[:n],y,w,all_at,HALF)
    assert int(rates[0,...,2].sum())==int(take.sum())
    if sink is not None:
        sink(key,t,task[slot[:n]],group[slot[:n]],anchors,j,d,y,w,all_at)
    return rates,dict(seed=seed,draws=n,offered=int(available.sum()),read=int((anchors[:n]>0).sum()),
                      fresh_failures=int(take.sum()),max_weight=float(w.max()))


def collect(root,k,code,sink=None):
    folder=root/'target20/search'
    task,group,m,base=setup(folder)
    d,inputs=receipts(k,code)
    path=folder/d['stem']
    controls2=[controls(path,r) for r in d['ranks']]
    cnt=sum(x[-1] for x in controls2)
    assert cnt.shape==(LAST+1,) and cnt.min()>0
    out=[one(path,r,c,x,task,group,m,base,cnt,code,sink=sink)
          for r,(c,x,_) in zip(d['ranks'],controls2,strict=True)]
    table0=out[0][0]+out[1][0]
    denom=[[int(cnt[:HALF+1].sum()),int(cnt[HALF+1:].sum())],[HALF+1,LAST-HALF]]
    assert np.array_equal(table0[0,...,0].sum((1,2)),denom[0])
    mass=np.bincount(6*task+group,base,minlength=30).reshape(5,6)
    assert np.abs(mass.sum(1)-.2).max()<1e-11
    slot_n=np.bincount(6*task+group,minlength=30).reshape(5,6)
    assert slot_n.sum()==N
    return dict(age=k,line=code,slots=slot_n.tolist(),task_mass=mass.tolist(),history=HISTORY,
                bank=BANK,cells=CELL,copies=MILD,inputs=inputs,actor=d['model']['sha'],
                groups=GROUP,labels=KIND,columns=STAT,ranks=[r for _,r in out],
                denominators=denom,min_per_tick=int(cnt.min()),max_per_tick=int(cnt.max()),
                weight=['draw','tick'],split=HALF,last=LAST,values=table0.tolist())


if __name__=='__main__':
    torch.set_num_threads(2)
    root,end,arm=sys.argv[1:]
    print(json.dumps(collect(Path(root),int(end),arm),indent=2,allow_nan=False))
