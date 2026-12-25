"""Summarize the separate diagnostic replays. Inputs stay on the simulation host."""
from hashlib import sha256
import json,math,sys
from pathlib import Path

SCRIPTS=["a36f51d8f7696cbd0fa0636af9feef7395d6e9663008f5a6af5b670b99f8d978","dcf21c5e755aea57f531d9ba3d63e70c533d8a4e1524339838a56a6eff7a6a65"]
OLD='93e8a39d3f3683838dcd5e6edfeda46a85e45e5192c2bb21ef53717988b4254b'
MIXED='1a85a60db24e54cc1698fcdfeda283de05a7fe591b92500548b575af2b855eb0'
CURRENT='5659720dcc110a881658c20ae5c3dbdd844837e74ce9acfd720b1c2afd1f7c27'
ERR=(0.0,0.0010045812361095228,88.78022850884904,0.08918695169750546)
NAMES='original linear path_linear precise reference_change path_change'.split()


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def data(d,i,r):
    folder=d/'data/target20/search/SearchGrowplainS74U36'
    p=folder/f'block-{i}-{r}.json'
    a=json.loads(p.read_bytes())
    assert (a['index'],a['rank'],a['source'],a['early'])==(i,r,'new8',8)
    assert a['file']==digest(folder/f'fit-{i}-{r}.pt')
    return a


def diagnostic(jobs,w,letter,pin):
    tag='FzProbeP29'+letter
    d=jobs/tag
    assert digest(d/'freeze.sha')==OLD
    assert digest(w/f'checkMatrix76{letter}.py')==pin
    assert (w/(tag+'.out')).read_text().splitlines()[-1]=='DONE'
    files=[]
    rows=[]
    blocks=[]
    for r in (0,1):
        p=d/f'matmul-audit-{r}.jsonl'
        files.append(digest(p))
        x=[json.loads(t) for t in p.read_text().splitlines()]
        # Nearby batches can use the same seed at different steps. Keep the order.
        j=0
        for i in range(17910,17914):
            a=data(d,i,r)
            assert a['proof'] and len(a['proof'])==len(set(e['t'] for e in a['proof']))
            subset=x[j:j+len(a['proof'])]
            j+=len(subset)
            for b,e in zip(subset,a['proof'],strict=True):
                assert b['mode']=='high' and b['gap']==e['full_gap']==0.
                assert (b['rank'],b['seed'],b['paths'])==(r,a['seed']+5+e['t'],e['paths'])
                assert b['precise']==[e[z] for z in ['difference_norm','reference_norm','full_relative']]
                assert b['precise'][2]<.001
                for k in NAMES:
                    diff,ref,rel=b[k]
                    assert all(math.isfinite(v) and v>=0. for v in b[k])
                    assert math.isclose(diff,ref*rel,rel_tol=1.e-10,abs_tol=1.e-14)
                assert math.isclose(math.hypot(*b['layers'].values()),b['original'][0],rel_tol=1.e-10,abs_tol=1.e-13)
            row=max(subset,key=lambda b:b['original'][2])
            blocks.append(dict(index=i,rank=r,n=len(subset),largest_relative=row['original'],
                               corresponding_precise=row['precise']))
        assert j==len(x)
        rows.extend(x)
    return dict(program=pin,files=files,n=len(rows),blocks=blocks,
                maximum={k:max(z[k][2] for z in rows) for k in NAMES})


def run(jobs,w):
    t='FzJudgePilotfz29'
    rejected=jobs/(t+'.reject-5b770a2')
    mixed=jobs/(t+'.mixed-bfd2ccf')
    assert digest(rejected/'freeze.sha')==OLD and digest(mixed/'freeze.sha')==MIXED
    partial=[[i,r] for r in (0,1) for i in range(17910,17914) if (r,i)!=(1,17913)]
    assert len(list(rejected.rglob('block-*.json')))==7
    prior=[]
    for i,r in partial:
        a=data(rejected,i,r)
        best=max(a['proof'],key=lambda v:v['full_relative'])
        prior.append(dict(index=i,rank=r,check=best))
    log=w/(t+'.log.reject-5b770a2')
    assert '[rank1]: AssertionError: '+str(ERR) in log.read_text()
    assert math.isclose(ERR[1],ERR[3]/ERR[2])
    assert len(list(mixed.rglob('block-*.json')))==8
    a,b=[diagnostic(jobs,w,k,pin) for k,pin in zip('ab',SCRIPTS,strict=True)]
    return dict(rejected=dict(log=digest(log),error=ERR,prior=prior),excluded=MIXED,old=OLD,
                both=a,backward=b,measurement=CURRENT)


if __name__=='__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])),sort_keys=True,indent=1,allow_nan=False))
