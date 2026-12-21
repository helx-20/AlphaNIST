"""Read only authenticated complete frozen replay chunks in episode order."""
from dataclasses import dataclass
from pathlib import Path

import torch

from warm_replay import BASE,COUNTS,FLAGS,HORIZON,WIDTH,banks,catalog,describe,digest,load


@dataclass
class Replay:
    x: torch.Tensor
    age: torch.Tensor
    target: torch.Tensor
    length: torch.Tensor
    failed: torch.Tensor
    slot: torch.Tensor
    task: torch.Tensor
    inputs: list

    def prior(self):
        return float(-self.target.double().mean())


def validate(index,rank,bank,source,mode):
    rows,meta=index['rows'],index['meta']
    k=COUNTS[rank] if mode=='live' else 4096
    seed=(720000 if mode=='live' else 730000)+rank
    assert meta['rank']==rank and meta['seed']==seed and meta['k']==k and meta['lanes']==4096
    assert meta['horizon']==HORIZON and meta['flags']==list(FLAGS) and meta['cap']==0.
    assert meta['actor_frozen'] and meta['source']==BASE and meta['catalog']==digest(source)
    assert meta['solver']==0 and meta['material']==bank['material'] and len(meta['signature'])==64
    if mode=='live':
        assert meta['cooling']=='16/4'
    sampler=meta['sampler']
    assert sampler['seed']==seed+27000 and sum(sampler['draws'])==sampler['total']>=k
    assert sampler['min_w']==sampler['max_w']==1. and sampler['p']==sampler['q']
    assert max(abs(x-.2) for x in sampler['p'])<1.e-10
    assert all(v.shape==(k,) for key,v in rows.items() if key!='flags')
    assert torch.all((0<=rows['slot'])&(rows['slot']<len(bank['cells'])))
    assert torch.all((0<=rows['lane'])&(rows['lane']<meta['lanes']))
    end=rows['first']+rows['length']
    assert (rows['first']>=0).all() and (end<=meta['ticks']).all()
    assert (rows['first'].diff()>=0).all() and int(end.max())==meta['ticks']
    # Every issued ticket of a lane precedes the next ticket of the same lane.
    order=rows['lane'].argsort(stable=True)
    prev,nxt=order[:-1],order[1:]
    boundary=rows['lane'][prev]!=rows['lane'][nxt]
    assert rows['first'][order[0]]==0 and (rows['first'][nxt[boundary]]==0).all()
    assert torch.equal(end[prev[~boundary]],rows['first'][nxt[~boundary]])
    assert torch.equal(rows['lane'][:4096].sort().values,torch.arange(4096))
    flags=rows['flags']
    assert flags.shape==(k,len(FLAGS)) and flags.dtype==torch.bool
    assert not flags[:,0].any() and flags.any(1).all()
    assert rows['length'].min()>0 and rows['length'].max()<=HORIZON
    assert torch.equal(flags[:,5],rows['length']==HORIZON)
    assert torch.equal(rows['safety'],flags[:,1:4].any(-1))
    assert torch.equal(rows['timeout'],~rows['safety']&~flags[:,4])
    assert torch.equal(rows['failed'],rows['safety']|rows['timeout'])
    assert describe(rows,bank['cells'])==index['summary']
    assert [(i,j) for i,j,n,h in index['chunks']]==[(i,i+4096) for i in range(0,k,4096)]
    for i,j,n,h in index['chunks']:
        assert int(rows['length'][i:j].sum())==n and len(h)==64


def data(root,ranks,mode='live'):
    root=Path(root)
    assert mode in ('smoke','live') and (tuple(ranks) in ((66,67),(966,),(967,),(968,)) or
                                          (mode=='smoke' and tuple(ranks)==(66,)))
    known=banks(root,fresh=968 in ranks)
    records=[]
    meta=[]
    for rank in ranks:
        folder=root/'target20'/'valueReplay'/f'{mode}-{rank}'
        path=folder/'index.pt'
        index=load(path)
        validate(index,rank,known[rank],catalog(root,rank),mode)
        records.append((folder,index))
        meta.append(dict(index=digest(path),stream=index['meta'],summary=index['summary']))
    assert len({v['stream']['signature'] for v in meta})==len(meta)
    def field(name):
        return torch.cat([idx['rows'][name] for _,idx in records])
    length=field('length')
    failed=field('failed')
    slot=field('slot')
    task=torch.cat([known[k]['cells'][idx['rows']['slot']].long()%5
                    for k,(_,idx) in zip(ranks,records,strict=True)])
    total=int(length.sum())
    x=torch.empty((total,WIDTH),dtype=torch.float32)
    cur=0
    for folder,index in records:
        for i,_,n,h in index['chunks']:
            path=folder/f'x-{i:06d}.pt'
            assert digest(path)==h
            raw=load(path)
            assert raw.dtype==torch.float32 and raw.shape==(n,WIDTH) and torch.isfinite(raw).all()
            x[cur:cur+n].copy_(raw)
            cur+=n
            del raw
    assert cur==total
    age=torch.arange(total)-torch.repeat_interleave(length.cumsum(0)-length,length)
    target=-torch.repeat_interleave(failed.float(),length)
    assert int((age==0).sum())==len(length) and age.min()==0 and age.max()<HORIZON
    return Replay(x,age,target,length,failed,slot,task,meta)
