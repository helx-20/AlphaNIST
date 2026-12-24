"""Test the stated 20% per-task opening target against conservative bounds from prior logs."""
from pathlib import Path
import json
import sys
from stride_parent import digest
from fixed_five import TASKS,verify

HERE=Path(__file__).resolve().parent
SIZE=8192


def limits(done,first=None):
    assert len(done)==5 and min(done)>=0
    if first is not None:
        assert len(first)==5 and min(first)>=0 and sum(first)==SIZE
    total=sum(done)
    # If the start is known, the final occupancies sum to SIZE and must
    # also be large enough to keep every component of the reset count nonnegative.
    lower=[max(x-(SIZE if first is None else first[i]),0) for i,x in enumerate(done)]
    upper=[min(total-sum(lower)+lower[i],x+SIZE-(0 if first is None else first[i]))
           for i,x in enumerate(done)]
    assert sum(lower)<=total<=sum(upper)
    return lower,upper


def interval(group,first=None):
    steps,done,clean,safety,assembled=[
        [sum(w['by_task'][i][j] for w in group) for i in range(5)] for j in range(5)]
    assert sum(steps)==len(group)*100*32*SIZE
    assert all(0<=c<=a<=c+s<=n<=t for c,a,s,n,t in zip(clean,assembled,safety,done,steps))
    lo,hi=limits(done,first)
    timeout=[n-c-s for n,c,s in zip(done,clean,safety)]
    return dict(start=group[0]['at']-100,end=group[-1]['at'],steps=steps,done=done,
                clean=clean,safety=safety,timeout=timeout,lower=lo,upper=hi)


def segment(d,start,end):
    assert d['solver_faults']==0
    first=[u+v for u,v in zip(*(r['first'] for r in d['first']),strict=True)]
    assert sum(first)==SIZE
    wins=d['windows']
    assert [w['at'] for w in wins]==list(range(start+100,end+1,100))
    whole=interval(wins,first)
    table=[interval(wins[i:i+10],first if i==0 else None) for i in range(0,len(wins),10)]
    for k in ('steps','done','clean','safety','timeout'):
        assert sum(whole[k])==d['total'][k]
        assert whole[k]==[sum(z) for z in zip(*(w[k] for w in table))]
    return dict(first=first,overall=whole,per_thousand=table)


def run(root,last):
    from span_transfer import lookup
    from span_restore import PARENT
    assert 60<=last<=69
    old=HERE/'AdaptiveS68U5000.json'
    previous=json.loads(old.read_bytes())
    assert previous['trace'][-1]['sha']==PARENT
    path,r=lookup(root,last*1000)
    p=HERE/f'long69span{last}.json'
    q=json.loads(p.read_bytes())
    verify(q)
    t=q['training']['span'+str(last)]
    assert t['sha']==r['model']['sha']==digest(path)
    assert t['release']==digest(path.parent/'record.json')
    assert t['parent']==r['parent']==PARENT
    assert t['log']==r['log'] and t['total']==r['total']
    assert r['parent_report']==digest(old) and r['entropy_off']==0
    return dict(tasks=list(TASKS),paths=[segment(previous,54000,59000),segment(r,59000,last*1000)],
                inputs={old.name:digest(old),p.name:digest(p)},release=t['release'])


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))
