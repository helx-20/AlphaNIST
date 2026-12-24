"""Recover true task counts at resets by conservation of the 8,192 running lanes."""
from collections import Counter


def validate_counts(a,n):
    assert len(a)==5 and all(type(q) is int and q>=0 for q in a) and sum(a)==n


def census(lines,first,seeds,used,windows,base):
    assert len(seeds)==len(first)==2 and len(set(seeds))==2
    times=[36] if used==36 else list(range(100,used+1,100))
    assert used==times[-1]
    assert [x['at'] for x in windows]==([] if used==36 else [base+u for u in times])
    live={}
    for x,seed in zip(first,seeds,strict=True):
        assert x['seed']==seed
        validate_counts(x['first'],4096)
        live[seed,0]=x['first']
    events=Counter()
    sequence={s:[] for s in seeds}
    pending={}
    for row in lines:
        if row.startswith('LONG_STEP '):
            _,s,i,*_=row.split()
            seed,at=int(s),int(i)
            assert seed in seeds and seed not in pending
            if at in times:
                pending[seed]=at
        if row.startswith('LONG_ACTIVE '):
            seed,at,*counts=map(int,row.split()[1:])
            assert seed in seeds and at in times and (seed,at) not in live
            assert pending.pop(seed,None)==at
            validate_counts(counts,4096)
            live[seed,at]=counts
            events[seed]+=1
            sequence[seed].append(at)
    assert not pending and all(events[s]==len(times) and sequence[s]==times for s in seeds)
    def combined(t):
        return [a+b for a,b in zip(*(live[s,t] for s in seeds),strict=True)]
    start=combined(0)
    previous=start
    total=[0]*5
    for w in windows:
        now=combined(w['at']-base)
        done=[a[1] for a in w['by_task']]
        assert len(done)==5 and all(type(q) is int and q>=0 for q in done)
        resets=[n+y-x for n,x,y in zip(done,previous,now,strict=True)]
        validate_counts(resets,sum(done))
        w.update(active=now,resets=resets)
        total=[x+y for x,y in zip(total,resets,strict=True)]
        previous=now
    ans=dict(first=start,last=combined(used))
    if windows:
        assert previous==ans['last']
        ans.update(resets=total)
        assert all(total[i]+start[i]-previous[i]==sum(w['by_task'][i][1] for w in windows)
                   for i in range(5))
    return ans
