"""Re-evaluate the nine matched endpoints on six continuation catalogs."""
import json
from pathlib import Path
import sys

import torch

from decay_data import STAMP as MATCH, manifest as matched
from decay_design import ARMS, OLD, PAIRS, check, grid
from search_confirm import keys
from search_training import pair
from state_risk import digest,load


BANKS=tuple(3650000+i*100 for i in range(6))
WORKERS=tuple(s+j for s in PAIRS for j in (0,1))
STAMP='6915268a6fd54f205deb35f8935eaf8430f0c1c563294cb47319671ec9b85408'


def folder(root,seed):
    assert seed in BANKS
    return root/'familiar53'/str(seed)


def row_key(worker):
    i=WORKERS.index(worker)
    return PAIRS[i//2]


def project(source,path,create):
    """Keep the exact task, tag and state order. Do not transfer training materials."""
    fields=('info','cells','state')
    data={k:source[k] for k in fields}
    if create and not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb') as stream:
            torch.save(data,stream)
    actual=load(path)
    assert set(actual)==set(fields) and actual['info']==source['info']
    for k in ('cells','state'):
        assert actual[k].dtype==source[k].dtype
        assert torch.equal(actual[k],source[k])
    return digest(path)


def exposures(root,report):
    t=grid()[report['name']+str(report['ranks'][0]['seed'])]
    assert report['arm']=='control' and report['stem']==t.stem and report['updates']==1000
    out=[]
    for s,r in zip(t.seeds,report['ranks'],strict=True):
        path=t.folder(root/'target20')/f'control-{s}.pt'
        assert r['seed']==s and digest(path)==r['record']
        c=load(path)['slots']['counts'].sum(0)[:,0]
        assert tuple(c.shape)==(8192,) and c.sum().item()==4096*32000
        out.append(dict(worker=s,bank=r['bank'],visited=int((c>0).sum()),min_steps=int(c.min())))
    return out


def prepare(root,create=False):
    data=matched()
    assert tuple(data['pairs'])==PAIRS and len(BANKS)==len(WORKERS)==len(set(BANKS))
    assert set(BANKS).isdisjoint(v['seed'] for v in data['banks'])
    ref=set()
    for x in data['banks']:
        p=root/'decay53'/str(x['seed'])/'bank.pt'
        assert digest(p)==x['bank']
        info=load(p)['info']
        ref.update(keys(load(p)))
    seen=set()
    banks=[]
    for s in PAIRS:
        name='ordinary'+str(s)
        t=grid()[name]
        f=Path(t.stem+'.json')
        assert digest(f)==OLD[name]
        report=json.loads(f.read_text())
        for worker,r in zip(t.seeds,report['ranks'],strict=True):
            ix=WORKERS.index(worker)
            seed=BANKS[ix]
            path=t.folder(root/'target20')/f'catalog-{worker}.pt'
            a=load(path)
            assert worker==r['seed']==a['seed'] and digest(path)==r['bank']
            assert a['info']==info and row_key(worker)==s
            z=keys(a)
            assert len(z)==8192 and not ((ref|seen)&z)
            seen.update(z)
            stamp=project(a,folder(root,seed)/'bank.pt',create)
            banks.append(dict(worker=worker,pair=s,seed=seed,gpu=ix%2,bank=stamp,source=r['bank']))
    assert len(seen)==49152 and len({x['bank'] for x in banks})==6
    return dict(matched=MATCH,diagnostic_only=True,stems=data['stems'],catalogs=banks,
                states=len(seen),updates=1000,steps=262144000,
                policy_order=list(ARMS),estimands=['long-ordinary','history-ordinary','long-history'])


def manifest():
    f=Path(__file__).with_name('familiarDesign53.json')
    assert digest(f)==STAMP
    return json.loads(f.read_text())


def endpoint(root,key):
    t=grid()[key]
    d=manifest()
    assert d['stems'][key]==t.stem
    r,path=check(root,key)
    if t.name!='ordinary':
        control=Path(t.control.stem+'.json')
        assert digest(control)==OLD['ordinary'+str(t.first)]
        pair(json.loads(control.read_text()),r)
    seen=exposures(root,r)
    targets=[v for v in d['catalogs'] if v['pair']==t.first]
    for x,v in zip(seen,targets,strict=True):
        assert x['worker']==v['worker'] and x['bank']==v['source']
    return r,path,seen


def job(root,key,seed,gpu):
    p=folder(root,seed)
    b,=[v for v in manifest()['catalogs'] if v['seed']==seed]
    assert gpu==b['gpu']==BANKS.index(seed)%2 and digest(p/'bank.pt')==b['bank']
    assert all(not (p/(key+ext)).exists() for ext in ('.json','-summary.json'))
    r,path,_=endpoint(root,key)
    assert all(not any(c.isspace() for c in str(x)) for x in (p,path))
    return ' '.join(map(str,(p,path,digest(path),b['bank'],r['log'])))


if __name__=='__main__':
    root=Path(sys.argv[1])
    if sys.argv[2:]==['prepare']:
        print(json.dumps(prepare(root,True),indent=2,allow_nan=False))
    else:
        assert len(sys.argv)==5
        print(job(root,sys.argv[2],int(sys.argv[3]),int(sys.argv[4])))
