"""Check frozen harvest counts, root ages and diversity against shared slot identities."""
import json
import sys
from pathlib import Path
import torch
import numpy as np
from frozen_harvest import MODES
from tree_slots import summarize_slots
from matched import sha


def aggregate(counts,records,mask,drop):
    slots=counts.sum(0)
    sel=slots[mask]
    s,done,f=map(int,sel[:,:3].sum(0))
    keep=mask[records[:,3]] & (records[:,-1]==2)
    root=records[keep,2]
    assert len(root)==f
    by_slot=slots[:,2]*mask
    hits=by_slot[by_slot>0]
    return dict(steps=s,completed=done,failed=f,raw10k=10000*f/s if s else None,
                initial_slots=len(hits),failed_roots=len(np.unique(root)),
                repeated_slots=int((hits>1).sum()),largest=int(hits.max(initial=0)),
                effective_slots=f*f/float(hits@hits) if f else None,
                cap_at_five=int(hits.clip(max=5).sum()),
                excluding_control_top_1=int(f-by_slot[drop[0]]),
                excluding_control_top_5=int(f-by_slot[drop[:5]].sum()),
                failures_by_group=counts[:,mask,2].sum(1).tolist())


def first_window(records,baseline):
    """Compare terminal events by tick and lane before the first possible split."""
    def events(r):
        return {tuple(row[:2]):tuple(row[2:]) for row in r[r[:,0]<=32]}
    a=events(baseline)
    b=events(records)
    common=a.keys()&b.keys()
    matched=sum(a[k]==b[k] for k in common)
    diff=(a.keys()^b.keys())|{k for k in common if a[k]!=b[k]}
    return dict(terminals=len(b),failed=sum(int(x[-1]==2) for x in b.values()),
                matched_with_control=matched,first_difference=int(min(diff)[0]) if diff else None)


def run(folder):
    table={}
    reference=None
    for mode in MODES:
        path=folder/(mode+'.pt')
        d=torch.load(path,map_location='cpu',weights_only=True)
        assert d['mode']==mode and d['ticks']==d['cfg']['ticks']==960 and d['cfg']['warmup']==0
        a=d['slot_totals']
        z=d['cumulative'].numpy()
        assert np.array_equal(z[-1],a['counts'].numpy())
        assert (np.diff(z,axis=0)>=0).all()
        groups,stats=summarize_slots(a,0)
        cells=a['cells'].numpy()
        n=d['cfg']['n']
        r=d['records'].numpy().astype(np.int64)
        tick,lane,root,slot,length,sixteenths,code=r.T
        assert np.array_equal(np.unique(tick*n+lane).size,len(tick))
        assert ((tick>0)&(tick<=960)&(lane>=0)&(lane<n)&(root>=0)).all()
        assert ((slot>=0)&(slot<len(cells))&(length>0)&(length<=350)).all()
        assert np.array_equal(root//n+length,tick)
        assert np.isin(code,[1,2]).all() and np.isin(sixteenths,[1,2,4,8,16,32]).all()
        assert np.all(np.bincount(root,weights=sixteenths)<=32)
        sort=root.argsort()
        assert ((np.diff(root[sort])!=0)|(np.diff(slot[sort])==0)).all()
        initial=root<n
        assert np.array_equal(slot[initial],d['starts'].numpy()[root[initial]])
        if reference is None:
            reference=d
            drop=np.argsort(-z[-1,:,:,2].sum(0),kind='stable')[:5]
            baseline=r
        else:
            assert d['cfg']==reference['cfg'] and d['signature']==reference['signature']
            assert torch.equal(d['starts'],reference['starts'])
            assert torch.equal(a['cells'],reference['slot_totals']['cells'])
            assert a['tags']==reference['slot_totals']['tags']
        for i,w in enumerate(z,1):
            assert w[:,:,0].sum()==i*320*n
            b=slot+len(cells)*((sixteenths>=16).astype(int)+(sixteenths==32))
            for col,sel in [(1,tick<=320*i),(2,(tick<=320*i)&(code==2))]:
                assert np.array_equal(w[:,:,col].flatten(),np.bincount(b[sel],minlength=3*len(cells)))
        if mode=='control':
            assert d['copies']==d['decisions']==0 and (sixteenths==16).all()
        elif mode=='split':
            assert d['copies']==d['decisions']>0 and d['repeat_events']==0
        else:
            assert d['copies']>d['decisions']>d['repeat_events']>0
        data={k:d[k] for k in ['copies','decisions','repeat_events']}
        window=first_window(r,baseline)
        data.update(digest=sha(path),slot_totals=stats,first_32=window,
                    same_first_32_terminals=bool(np.array_equal(r[tick<=32],baseline[baseline[:,0]<=32])))
        assert data['same_first_32_terminals']==(window['first_difference'] is None)
        for name,counts,items in [('all',z[-1],r),('last640',z[-1]-z[0],r[tick>320])]:
            masks=[('overall',cells>=0),('nongear',cells%5!=0)]
            masks.extend((key,cells%5==i) for i,key in enumerate(d['cfg']['tasks']))
            data[name]={key:aggregate(counts,items,sel,drop) for key,sel in masks}
        table[mode]=data
    differences={}
    for mode in MODES[1:]:
        ratios={}
        for name in ('all','last640'):
            for subset in ('overall','nongear'):
                c=table['control'][name][subset]
                m=table[mode][name][subset]
                ratios[name+'_'+subset]={k:m[k]/c[k] if c[k] else None for k in
                    ('failed','raw10k','initial_slots','failed_roots','cap_at_five','excluding_control_top_1',
                     'excluding_control_top_5')}
        differences[mode+'_over_control']=ratios
    return dict(config=reference['cfg'],initial_signature=reference['signature'],
                control_top_5=drop.tolist(),arms=table,ratios=differences)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
