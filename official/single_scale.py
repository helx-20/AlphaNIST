"""Size of one conditional event relative to a full two-device raw gradient sum."""
import json,sys
from pathlib import Path
import numpy as np
import torch

from cycle_fit import PREFIX
from freeze_report import POLICY,NETS,LAW,RISK,D,sha
from single_report import METHODS,TIMES,collect,savings

CODE='eafcda026b883a1022c33e84ff61f2e7a3455641a5b30105b58cff48e354511d'
PIN='bb9bc283deea0fd0bc880da22eb72986e6d22c52c4dfbfa4dd2dcd24f4b3e869'


def totals(gram,y):
    n=len(y)
    assert n>=8 and n%4==0 and gram.shape==(n,n) and y.shape==(n,2)
    np.testing.assert_allclose(gram,gram.T,rtol=1.e-10,atol=1.e-8)
    assert np.isfinite(y).all() and np.isfinite(gram).all()
    squares=gram.trace()
    cross=gram.sum()
    v=(squares-cross/n)/(n-1)
    assert v>0
    # Leave one pair out. Keep each event time at equal mass in the numerator.
    leave=(squares-gram.diagonal()-(cross-2.*gram.sum(1)+gram.diagonal())/(n-1))/(n-2)
    assert (leave>0).all()
    m=y.mean(0)
    submean=y.reshape(-1,4,2).mean(0)
    drops=m[None]+(np.tile(submean,(n//4,1))-y)/(n-4)
    proxies=m/v
    residual=drops/leave[:,None]
    # Jackknife within four strata defined before simulation. Each drop omits an entire dual-card batch.
    def err(a):
        a=a.reshape(n//4,4,-1)
        return np.sqrt((1.-4./n)*np.square(a-a.mean(0)).sum((0,1)))
    sd=err(residual)
    items={}
    for j,k in enumerate(METHODS):
        q=proxies[j]
        items[k]=dict(saved=m[j],fraction=q,se=sd[j],interval=[q-1.96*sd[j],q+1.96*sd[j]],
                      min_delete=float(residual[:,j].min()),max_delete=float(residual[:,j].max()))
    return dict(count=n,second=squares/n,signal=(cross-squares)/(n*(n-1)),
                variance=v,variance_se=float(err(leave)[0]),methods=items)


def run(jobs,source):
    assert sha(source)==PIN
    src=json.loads(source.read_bytes())
    assert src['policy']==POLICY and src['network']==NETS
    job=jobs/'FzControlRunfz11'
    assert sha(job/'freeze.sha')==CODE
    assert (jobs.parent/'NIST-official'/(job.name+'.out')).read_text().endswith('DONE\n')
    root=job/PREFIX
    assert len(list(root.glob('gradient-*.pt')))==64 and len(list(root.glob('block-*.json')))==128
    sig={}
    y=[]
    for k in METHODS:
        blocks,proof=collect(jobs,False,k,sig)
        assert [r['digest'] for r in proof]==src['raw'][k]['files']
        net=[savings(b)[4] for b in blocks]
        assert abs(np.mean(net)-src['marginal'][k]['all']['all']['net'])<1.e-6
        y.append(net)
    assert len(sig)==128
    raw=[]
    g=torch.empty(64,D,dtype=torch.double)
    for i in range(500,564):
        pair=[]
        for rank in (0,1):
            f=root/f'block-{i}-{rank}.json'
            a=json.loads(f.read_bytes())
            assert a['rank']==rank and a['seed']==7700000+20*i+rank and a['index']==i
            assert (a['actor'],a['table'],a['risk'],a['nets'])==(POLICY,LAW,RISK,NETS)
            assert a['arm']=='control' and a['copies']==a['forks']==a['totals'][0]==0
            assert not a['active'] and a['incoming']==[0,0,4096,0] and a['warm']==352
            assert a['replay_max']==0. and sum(a['ages'])==4096
            s=sig[i,rank]
            assert tuple(a[k] for k in ('slots','first','rng','before','end'))==s[:4]+s[-1:]
            pair.append(sha(f))
        p=root/f'gradient-{i}.pt'
        blob=torch.load(p,weights_only=True,map_location='cpu')
        assert list(blob)==['raw_sum']
        z=blob['raw_sum']
        assert z.shape==(D,) and z.isfinite().all() and z.dtype==torch.float64
        g[i-500]=z
        raw.append(dict(index=i,pair=pair,sha=sha(p)))
    gram=(g@g.T).numpy()
    r=totals(gram,np.array(y).T)
    return dict(base=PIN,code=CODE,policy=POLICY,law=LAW,raw=raw,result=r)


if __name__=='__main__':
    torch.set_num_threads(2)
    report=run(Path(sys.argv[1]),Path(sys.argv[2]))
    print(json.dumps(report,sort_keys=True,indent=1,allow_nan=False))
