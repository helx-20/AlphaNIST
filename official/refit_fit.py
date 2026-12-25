"""One locked split, followed by one deterministic full fit. Rebuild before accepting any cache."""
import json
import sys
from pathlib import Path
import hashlib
import torch
from refit_head import load_refit,SOURCES,OLD,BATCHES,CUTOFF
from refit_panels import sources,collect,AGES,NAMES,sha
from refit_valid import evaluate
from fork_head import fit_xy


def tensor_sha(*arrays):
    m=hashlib.sha256()
    for x in arrays:
        m.update(str((tuple(x.shape),x.dtype)).encode())
        m.update(x.contiguous().numpy().tobytes())
    return m.hexdigest()


def signature(params):
    return tensor_sha(*(params[k] for k in sorted(params)))


def receipt(x,y,hold,source,age):
    def row(i):
        assert i.any()
        z=y[i]
        return dict(n=int(i.sum()),negative=int((z[:,0]<0).sum()),means=z.mean(0).tolist())
    return dict(input=tensor_sha(x,y,hold,source,age),n=len(age),train=row(~hold),valid=row(hold),
                ages={name:{str(t):[row((source==k)&(age==t)&(hold==flag)) for flag in (False,True)]
                            for t in AGES[k]} for k,name in enumerate(NAMES)})


def deliver(obj,path):
    text=(json.dumps(obj,sort_keys=True,allow_nan=False,indent=1)+'\n').encode()
    if not path.exists():
        with path.open('xb') as f:
            f.write(text)
    assert text==path.read_bytes()
    print(sha(path),path,flush=True)


def run(jobs,base,mode):
    assert mode in ('probe','check','final')
    old,docs=sources(base)
    small=mode=='probe'
    x,y,hold,source,age=collect(jobs,old,docs,small)
    a=receipt(x,y,hold,source,age)
    print('input',a['input'],len(x),int(hold.sum()),flush=True)
    props={k:old[k] for k in ('actor','law','risk','nets','pin')}
    spec=dict(**props,version=2,old=OLD,blocks=BATCHES,cutoff=CUTOFF,sources=SOURCES,label='suffix')
    path=base/'refitHold76.json'
    if mode!='final':
        params=fit_xy(x[~hold],y[~hold])
        out=evaluate(jobs,old,dict(params=params),docs,small)
        meta=dict(**spec,data=a,partial=signature(params),**out)
        if small:
            print('Probe only',meta['partial'],out['rank']['early']['8'])
        else:
            deliver(meta,path)
        return
    report=json.loads(path.read_bytes())
    assert report['data']==a and all(report[k]==json.loads(json.dumps(v)) for k,v in spec.items())
    assert signature(fit_xy(x[~hold],y[~hold]))==report['partial']
    params=fit_xy(x,y)
    target=base/'refitHead76.pt'
    record=dict(**spec,params=params,holdout=sha(path),data=a['input'])
    if not target.exists():
        with target.open('xb') as f:
            torch.save(record,f)
    sig=sha(target)
    saved=load_refit(target,sig,old,'cpu')
    assert saved.keys()==record.keys()
    assert all(saved[k]==record[k] for k in record if k!='params')
    assert all(torch.equal(saved['params'][k],v) for k,v in params.items())
    meta=dict(**spec,head=sig,data=a,holdout=sha(path),params=signature(params),partial=report['partial'])
    deliver(meta,base/'refitLog76.json')
    print(sig,flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    run(Path(sys.argv[1]),Path.cwd(),sys.argv[2])
