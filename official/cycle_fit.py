"""Pool complete episodes from two independent sets. Center vectors stay on the host."""
import json
from pathlib import Path
import sys
import torch
from freeze_report import POLICY,NETS,LAW,RISK,D,sha
from cycle_rule import length_fit,FULL,TIMES

VER='fz9'
CODE='b332cffa84d089404a34e98599c970aea62d462fc4a6e372060e95e295963445'
PREFIX=Path("data/target20/search/SearchGrowplainS74U36")


def path_for(jobs,name):
    root=jobs/('Fz'+name+VER)
    assert sha(root/'freeze.sha')==CODE
    return root/PREFIX


def read(root,i,j,arm,*,identity=(POLICY,NETS,LAW,RISK)):
    f=root/f'block-{i}-{j}.json'
    r=json.loads(f.read_text())
    assert (r['actor'],r['nets'],r['table'],r['risk'])==identity
    assert (r['index'],r['rank'],r['seed'],r['arm'])==(i,j,7700000+20*i+j,arm)
    assert len(r['material'])==64 and r['drawn']>=FULL
    return r,sha(f)


def pool(parts):
    """One batch may have a different duration from the others."""
    grad=None
    length=0.
    for x in parts:
        if grad is None:
            grad=torch.zeros_like(x['vector'])
        grad.add_(x['vector'])
        length+=float(x['time'])
    assert length>0 and torch.isfinite(grad).all()
    return grad/length,length

def fit(root):
    batches=[]
    bindings=[]
    material={}
    for i in range(2000,2016):
        for j in range(2):
            r,h=read(root,i,j,'calibrate')
            f=root/f'fit-{i}-{j}.pt'
            assert r['file']==sha(f) and r['calibration'] is None and r['proof']==[]
            if j not in material:
                material[j]=r['material']
            assert r['material']==material[j]
            item=torch.load(f,map_location='cpu',weights_only=True)
            assert set(item)=={'vector','time','parts'} and float(item['time'])==r['time']
            assert 0<r['time']<=2.097*r['steps'] and FULL<=r['steps']<=350*FULL
            assert item['vector'].shape==(D,) and item['vector'].dtype==torch.double
            assert tuple(item['parts'])==TIMES
            for t,n in zip(TIMES,r['counts'],strict=True):
                x=item['parts'][t]
                assert x.shape==(n,3) and 0<n<=FULL and t+x[:,2].max()<=350
                assert float(x[:,2].min())>=1 and (x[:,2]==x[:,2].long()).all()
            assert sorted(r['counts'],reverse=True)==r['counts']
            batches.append(item)
            bindings.append(dict(batch=i,rank=j,sha=h,file=r['file'],initial=r['initial'],random=r['random']))
    for k in ('sha','initial','file','random'):
        assert len(set(row[k] for row in bindings))==32
    tables={t:length_fit(*torch.cat([x['parts'][t] for x in batches]).T) for t in TIMES}
    ab=[pool(batches[i:i+16]) for i in (0,16)]
    return dict(actor=POLICY,nets=NETS,table=LAW,risk=RISK,material=material,
                centers=[x[0] for x in ab],times=[x[1] for x in ab],tables=tables,raw=bindings)


def compare(a,b):
    if torch.is_tensor(a):
        assert a.dtype==b.dtype and torch.equal(a,b)
    elif isinstance(a,dict):
        assert tuple(a)==tuple(b)
        for k,x in a.items():
            compare(x,b[k])
    elif isinstance(a,list):
        for x,y in zip(a,b,strict=True):
            compare(x,y)
    else:
        assert a==b


def short(r):
    a,b=r['centers']
    return dict(norm=[float(x.norm()) for x in (a,b)],cosine=float(a@b/(a.norm()*b.norm())),
                weight_time=r['times'],length_table={t:dict(n=int(m['count'].sum()),
                mean=float(m['total'].sum()/m['count'].sum()),lo=float(m['estimate'].min()),
                hi=float(m['estimate'].max())) for t,m in r['tables'].items()})


if __name__=='__main__':
    jobs,file=map(Path,sys.argv[1:])
    torch.set_num_threads(2)
    dest=fit(path_for(jobs,'CalibrateRun'))
    if not file.exists():
        with file.open('xb') as f:
            torch.save(dest,f)
    compare(dest,torch.load(file,map_location='cpu',weights_only=True))
    print('CYCLE_PIN',sha(file))
    print(json.dumps(short(dest),allow_nan=False))
