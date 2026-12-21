"""Audit a fixed prefix of starts, then pack all its critic inputs by episode."""
from itertools import combinations
from pathlib import Path

import torch

from capture import check_disjoint
from fork_panel import FLAGS, outcomes
from state_risk import load, digest


BASE = '95cc37b7206a80ddf1cd6890c95b71652fabf048fad1bb41a540fafec4fad0fd'
COUNTS = {66:81920,67:81920,966:40960,967:81920,968:81920}
HORIZON = 350
WIDTH = 278


def catalog(root, rank):
    if rank==968:
        return root/'target20/valueReplay/live-968/catalog-968.pt'
    return root/'target20'/('checkA' if rank>=900 else 'runA')/f'catalog-{rank}.pt'


def banks(root,*,fresh=False):
    catalogs={k:load(catalog(root,k)) for k in COUNTS if fresh or k!=968}
    for k,c in catalogs.items():
        assert c['seed']==k and c['cells'].shape==(8192,)
        assert c['mu'].shape==(4096,13) and c['friction'].shape==(4096,14,3)
    for x,y in combinations([*catalogs.values(),load(root/'validation8741/bank.pt')],2):
        check_disjoint(x,y)
    return catalogs


def completed(ticket, age, slot, flags, k):
    """Index by issuance order. Keep late finishes even if later starts end sooner."""
    assert ticket.shape==age.shape==slot.shape and ticket.ndim==2
    assert flags.shape==(*ticket.shape,len(FLAGS)) and flags.dtype==torch.bool
    assert (ticket>=0).all() and k>0 and (age>=0).all() and (age<HORIZON).all()
    fault,bad=outcomes(flags)
    done=flags.any(-1)
    assert not fault.any() and (done | (age+1<HORIZON)).all()
    assert (flags[...,5]==(age+1==HORIZON)).all()
    t,lane=torch.where(done & (ticket<k))
    root=ticket[t,lane].long()
    assert len(root)==k
    order=root.argsort()
    assert torch.equal(root[order],torch.arange(k))
    t,lane=t[order],lane[order]
    length=age[t,lane].long()+1
    first=t-length+1
    assert (first>=0).all()
    terminal=flags[t,lane]
    safety=terminal[:,1:4].any(-1)
    timeout=~safety & ~terminal[:,4]
    assert (terminal[:,5] | ~timeout).all()
    assert torch.equal(safety|timeout,bad[t,lane])
    assert int((ticket<k).sum())==int(length.sum())
    return dict(lane=lane,first=first,length=length,slot=slot[t,lane].long(),
                flags=terminal,safety=safety,timeout=timeout,failed=safety|timeout)


def indices(rows, ticket, age, slot, start, stop):
    """Return flat chronological input locations for a contiguous range of roots."""
    assert 0<=start<stop<=len(rows['length'])
    lengths=rows['length'][start:stop]
    episode=torch.repeat_interleave(torch.arange(start,stop),lengths)
    offset=torch.arange(len(episode))-(lengths.cumsum(0)-lengths)[episode-start]
    t=rows['first'][episode]+offset
    lane=rows['lane'][episode]
    assert torch.equal(ticket[t,lane],episode) and torch.equal(age[t,lane],offset)
    assert torch.equal(slot[t,lane],rows['slot'][episode])
    return t*ticket.shape[1]+lane


def describe(rows, cells):
    by_task=cells[rows['slot']].long()%5
    def group(v):
        out=torch.zeros(5,dtype=torch.long)
        return out.scatter_add_(0,by_task,v.long()).tolist()
    return dict(episodes=group(torch.ones_like(by_task)),steps=group(rows['length']),
                unsafe=group(rows['safety']),time_out=group(rows['timeout']),
                late=group(rows['length']>320),late_failed=group((rows['length']>320)&rows['failed']),
                simultaneous=group(rows['safety']&rows['flags'][:,4]),
                distinct_slots=len(rows['slot'].unique()))


def save(path,obj):
    with Path(path).open('xb') as f:
        torch.save(obj,f)


def pack(folder, stream, features, k, cells, meta):
    ticket,age,slot,flags=(torch.stack(s) for s in stream)
    assert features.shape==(*ticket.shape,WIDTH) and features.dtype==torch.float32
    rows=completed(ticket,age,slot,flags,k)
    assert ((rows['slot']>=0)&(rows['slot']<len(cells))).all()
    chunks=[]
    for i in range(0,k,4096):
        j=min(k,i+4096)
        idx=indices(rows,ticket,age,slot,i,j)
        data=features.view(-1,WIDTH).index_select(0,idx)
        assert torch.isfinite(data).all()
        path=folder/f'x-{i:06d}.pt'
        save(path,data)
        chunks.append((i,j,len(data),digest(path)))
    summary=describe(rows,cells)
    save(folder/'index.pt',dict(meta=meta,rows=rows,summary=summary,chunks=chunks))
    return summary
