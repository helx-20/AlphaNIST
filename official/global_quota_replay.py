"""CPU-only replay of archived quartet records, with uncertainty from unknown class means bounded."""
from pathlib import Path
import hashlib
import sys
import json
import torch
from global_quota import quota,metrics
from test_clean_gram import check


def replay(q,d):
    gram=q['gram'].double()
    v=gram.diagonal(dim1=1,dim2=2).flatten().contiguous()
    assert v.shape==(131072,) and (v>=0).all()
    n=quota(v,d)
    m=metrics(gram,n,d)
    assert m.shape==(13,) and torch.isfinite(m).all()
    counts=torch.bincount(n,minlength=21)[1:]
    energy=torch.zeros(21,dtype=torch.float64).scatter_add_(0,n,v)[1:]
    assert counts.sum()==len(v)
    assert (counts*torch.arange(1,21)).sum()==20*len(v)//d
    return dict(used=counts.tolist(),energy=energy.tolist(),uniform=m[:2].tolist(),upper=m[2:7].tolist(),
                proxy=m[10].item(),prices=m[11:].tolist())


def one(root,rank,u):
    path=root/f'quartets-{rank}-{u}.pt'
    q=torch.load(path,map_location='cpu',weights_only=True)
    check(q,rank,u)
    total=q['gram'].double().sum()
    diag=q['gram'].double().diagonal(dim1=1,dim2=2)
    repeat=(4*diag.sum()-total)/(131072**2)
    phase=((20*diag/q['counts']).sum()-total)/(131072**2)
    return dict(seed=rank,update=u,hash=hashlib.sha256(path.read_bytes()).hexdigest(),
                old=[repeat.item(),phase.item()],four=replay(q,4),eight=replay(q,8))


if __name__=='__main__':
    torch.set_num_threads(3)
    f=Path(sys.argv[1])
    assert f.name in ('CleanRowsgGrowplainS80U8','CleanBothgGrowplainS80U8')
    print(json.dumps(dict(tag=f.name,rows=[one(f,k,u) for u in (1,8) for k in (80,81)]),allow_nan=False))
