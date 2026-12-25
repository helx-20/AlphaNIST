"""Compare timing fields of the three aligned entropy-on continuations."""
import re,json,sys
from pathlib import Path
from statistics import median
from hashlib import sha256

RUNS={'plain':'SearchGrowplainS74U4000','head':'RenewHeadS74U4000','duration':'RenewDurationS74U4000'}


def read_log(root,stem,workers=2,*,end=76000):
    assert end in (76000,80000)
    assert workers in (2,4)
    proof=(root/(stem+'.json')).read_bytes()
    d=json.loads(proof)
    raw=(root/(stem+'.log')).read_bytes()
    assert stem==d['stem'] and d['log']==sha256(raw).hexdigest()
    assert d['updates']==d['entropy_on']==4000 and d['age']==end and d['entropy_off']==0
    assert sum(r[0] for r in d['training'])==workers*4096*32*4000
    assert [a['fit']['at'] for a in d['refresh']]==[64000,128000]
    s=raw.decode()
    start=re.findall(fr'Learning iteration (\d+)/{end+1}\b',s)
    assert list(map(int,start))==list(range(end-3999,end+1))
    lines=[(m.group(1),float(m.group(2))) for m in re.finditer(
        r'(?m)^[ \t]*(Collection|Learning|Iteration) time: ([0-9.]+)s[ \t]*$',s)]
    assert [r[0] for r in lines]==['Collection','Learning','Iteration']*4000
    vals=[v for _,v in lines]
    collect,learn,step=[vals[i::3] for i in range(3)]
    assert min(vals)>0
    assert all(abs(a+b-c)<.00601 for a,b,c in zip(collect,learn,step,strict=True))
    t=[3600*int(h)+60*int(m)+int(v) for h,m,v in re.findall(r'Time elapsed: (\d+):(\d+):(\d+)',s)]
    assert len(t)==4000
    sums=0.
    for a,b,y in zip(collect,learn,t,strict=True):
        sums+=a+b
        assert abs(sums-y)<1.2
    times=sorted(map(float,re.findall(r'Training time: ([0-9.]+) seconds',s)))
    assert len(times)==workers and times[0]>sums-4.
    spans=[]
    for i in range(0,4000,1000):
        b=slice(i,i+1000)
        spans.append(dict(end=end-3000+i,collect=round(sum(collect[b]),3),learn=round(sum(learn[b]),3),
                          cumulative=t[i+999],final_update=step[i+999]))
    return dict(stem=stem,proof=sha256(proof).hexdigest(),log=d['log'],model=d['model'],parent=d['parent'],
                rows=spans,training=times,median_collect=median(collect),median_learn=median(learn),
                collect=round(sum(collect),3),learn=round(sum(learn),3),seconds=t[-1])


def run(root):
    z={m:read_log(root,n) for m,n in RUNS.items()}
    assert len({t['parent'] for t in z.values()})==1 and len({t['log'] for t in z.values()})==3
    return z


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
