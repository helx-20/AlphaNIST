"""Descriptive risk sets after a first high within-step reading and no prior endpoint warning.
Check completed nonterminal steps only. Each alarm has controls from that bank/task/time.
"""
import sys,json
from pathlib import Path
import numpy as np
import torch
from phase_check import BASE,LANES,BLOCK,SCAN,MODEL,PLAN,VIEW,hashed,profile,classify,value,totals

H=(1,8,32,375)


def clock(samples,length,last):
    assert length.ndim==1 and length.min()>0 and length.max()<=375
    end=np.cumsum(length)-1
    start=end+1-length
    assert samples.shape==(end[-1]+1,32) and last.shape==(len(samples),)
    assert np.isfinite(samples).all() and np.isfinite(last).all()
    assert np.array_equal(last>50,samples[:,-1]>50)
    hidden=samples[:,:31].max(1)>50
    visible=last>5
    row=np.arange(len(last))
    fired=np.minimum.reduceat(np.where(hidden|visible,row,len(last)),start)
    stop=np.minimum(fired,end)
    # A simultaneous original warning is excluded. No future information is used to form an alert.
    yes=(stop<end)&hidden[stop]&~visible[stop]
    assert np.all(stop>=start)
    return stop-start+1,yes


def table(bank,task,length,halt,alarm,code):
    assert length.shape==bank.shape==task.shape==halt.shape==alarm.shape==code.shape
    assert (halt>=1).all() and (halt<=length).all() and np.all(halt[alarm]<length[alarm])
    rows=[]
    for b in np.unique(bank):
        for k in range(5):
            m=(bank==b)&(task==k)
            if not m.any():
                continue
            t0=halt[m]
            n=length[m]
            z=alarm[m]
            c=code[m]
            for t in np.unique(t0[z]):
                a=z&(t0==t)
                # Future alarms can be controls today, because their signal hasn't occurred yet.
                r=t0>t
                assert a.any() and not (a&r).any() and np.all(n[a|r]>t)
                def sent(u):
                    y=c[u]
                    dist=n[u]-t
                    return dict(n=int(u.sum()),won=int((y==0).sum()),other=int((y>1).sum()),
                                f=[int(((y==1)&(dist<=h)).sum()) for h in H])
                rows.append(dict(bank=int(b),task=k,t=int(t),a=sent(a),r=sent(r)))
    return rows


def summary(rows):
    def counts(col,matched):
        u=[s[col] for s in rows if not matched or s['r']['n']]
        f=[sum(v['f'][j] for v in u) for j in range(4)]
        out=dict(n=sum(v['n'] for v in u),won=sum(v['won'] for v in u),other=sum(v['other'] for v in u),f=f)
        assert f==sorted(f) and out['won']+out['other']+f[-1]==out['n']
        return out
    r=[s for s in rows if s['r']['n']]
    exp=[sum(s['a']['n']*s['r']['f'][j]/s['r']['n'] for s in r) for j in range(4)]
    return dict(cells=len(rows),support=len(r),all=counts('a',False),match=counts('a',True),
                control=counts('r',True),expected=exp)


def compute(root,phase,ver):
    assert phase in ('formal','pilot') and ver=='a'
    doc=BASE/f'phase120{phase}.json'
    src=json.loads(doc.read_bytes())
    p=src['proof']
    path=root/'case120phase'/f'{phase}{ver}.pt'
    assert hashed(path)==p['archive'] and p['phase']==phase
    assert p['algorithm']==hashed(BASE/'phase_stats.py') and p['checker']==hashed(BASE/'phase_check.py')
    assert (p['model'],p['plan'],p['view'],p['collector'])==(MODEL,PLAN,VIEW,SCAN)
    a=torch.load(path,weights_only=True,map_location='cpu',mmap=True)
    assert len(p['rows'])==len(a['rows'])==(40 if phase=='formal' else 2)
    sectors=[]
    for j,(r,m) in enumerate(zip(a['rows'],p['rows'],strict=True)):
        assert all(r[k]==m[k] for k in ('bank','noise','draw'))
        z=r['samples'].numpy()
        n=r['length'].numpy().astype(np.int64)
        last=r['path'][:,7].numpy()
        assert n.sum()==len(last)==m['n'] and len(n)==LANES
        c=classify(r['y'][:,1:].numpy(),n).astype(int)
        data=profile(z,n,last,c==1)
        halt,alarm=clock(z,n,last)
        data.update(task=np.arange(LANES)//BLOCK,code=c,bank=np.full(LANES,j//8),
                    halt=halt,alarm=alarm,length=n)
        sectors.append(data)
    joined={k:np.concatenate([u[k] for u in sectors]) for k in sectors[0]}
    assert value(totals(joined))==src['panels']
    rows=table(*(joined[k] for k in ['bank','task','length','halt','alarm','code']))
    results={}
    for k in (-1,0,1,2,3,4):
        m=(joined['task']==k) if k!=-1 else np.ones(len(joined['task']),bool)
        q=summary([r for r in rows if k==-1 or r['task']==k])
        force=m&(joined['code']==1)
        hidden=force&joined['alarm']
        late=joined['signal']<=5
        main=src['panels'][str(k)]['force']
        assert q['all']['n']==(m&joined['alarm']).sum()
        assert q['all']['f'][-1]==hidden.sum() and (hidden&late).sum()==main['before'][1]
        assert (hidden&~late).sum()<=main['before'][3]
        assert force.sum()==main['n']
        q.update(force=force.sum(),first=(force&(joined['length']==1)).sum(),silent=(hidden&late).sum())
        results[str(k)]=q
    return value(dict(phase=phase,horizons=list(H),source=hashed(doc),archive=p['archive'],
                      reader=hashed(Path(__file__)),rows=rows,summary=results))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(compute(Path(sys.argv[1]),*sys.argv[2:]),allow_nan=False,sort_keys=True,separators=(',',':')))
