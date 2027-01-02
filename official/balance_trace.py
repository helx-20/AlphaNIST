"""Read every 200th released policy, with the same release proof and learning rate as the score snapshot."""
from pathlib import Path
import json,sys
import torch
from clean_snapshot import snapshot
from clean_review import checkpoint,fields,load,sha,BASE

STD='distribution.std_param'


def stddev(f):
    y=load(f)['actor_state_dict'][STD]
    assert y.shape==(8,) and torch.isfinite(y).all() and (y>0).all()
    return y.tolist()


def timeline(home,shared,tag,version,end,parent,entropy):
    assert entropy in (0.,.0024)
    assert end>0 and end%200==0 and sha(parent)==BASE
    cert=snapshot(home,shared,tag,version,end)
    start=cert['checkpoint']['iteration']-end
    assert start in (92000,113000) and load(parent)['iter']==start
    job=home/'work/jobs'/tag
    log=(home/'work/NIST-official'/(tag+'.log')).read_bytes()
    log=log[:log.rfind(b'\n')+1].decode('utf-8')
    lr={}
    for seed,u,ent,x in fields(log,'POOL_UPDATE'):
        if int(u)>end: continue
        assert float(ent)==entropy and seed in cert['streams']
        assert seed not in lr.setdefault(int(u),{})
        lr[int(u)][seed]=float(x)
    assert len(lr)==end and all(set(r)==set(cert['streams']) and len(set(r.values()))==1 for r in lr.values())
    series=[]
    for u in range(200,end+1,200):
        age=start+u
        rate=next(iter(lr[u].values()))
        proof=checkpoint(job,log,u,rate,leg=cert['leg'])
        f,=job.glob(f'logs/rsl_rl/nist/*/model_{age}.pt')
        assert proof['iteration']==age and proof['adam']==20*(age+1) and proof['sha']==sha(f)
        assert not f.with_suffix('.unverified').exists()
        series.append(dict(**proof,sd=stddev(f)))
    assert all(series[-1][k]==v for k,v in cert['checkpoint'].items())
    return dict(entropy=entropy,run=tag,parent=BASE,version=version,screen=cert['screen'],age=start,start=stddev(parent),
                sha_launch=cert['sha_launch'],updates=end,series=series)


if __name__=='__main__':
    from functools import partial
    torch.set_num_threads(2)
    h,s,t,v,e,f,coef,score,risk=sys.argv[1:]
    if risk!='-':snapshot=partial(snapshot,score=Path(score),risk=risk)
    print(json.dumps(timeline(Path(h),Path(s),t,v,int(e),Path(f),float(coef)),allow_nan=False))
