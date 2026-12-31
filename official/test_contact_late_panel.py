"""Validate two real parents, canonical labels, both existing controls and 30 statistics."""
from pathlib import Path
import numpy as np
import sys,json
import torch
import contact_late_panel as p
from contact_late_stats import effects,compare,SEED,ARMS
from probe_stats import intervals


def reject(fn,*args):
    try:
        fn(*args)
    except (AssertionError,KeyError):
        return
    raise AssertionError('mismatch accepted')


def parents():
    prev=p.verify_reasons(p.f.report('flexPoint88.json'))
    for a in p.AGES:
        std=p.f.report(f'sevenPoint{a}.json')
        for m,tag in p.METHOD.items():
            v=prev['training'][m]
            if m in ('A','DR'):
                r=std['training'][p.normal.key(88,tag,a)]
            else:
                base=json.loads((p.f.HERE/p.extra.bags.names(tag,88)[0]).read_bytes())
                meta=dict(age=a*1000,stem=tag.capitalize()+'GrowplainS82U4000',
                          code='1'*40,bank=base['bank'],parent=base['actor'],method='growplain',
                          ticks=(a-88)*32000,arm='control',solver_faults=0,entropy_on=(a-88)*1000,entropy_off=0,
                          model={'sha':'2'*64},log='3'*64,first=[],initial=[],pilot='4'*64,lr=.00001,
                          training=[],changes=[dict(at=t) for t in (64000,128000) if t<=(a-88)*32000])
                r=p.extra.release(88,tag,a,base,meta,meta['code'])
                reject(p.extra.release,88,tag,a,base,dict(meta,parent='2'*64),meta['code'])
                label=p.extra.key(88,tag,a)
                assert p.extra.parse(label)==(88,tag,a)
                for wrong in (label[:-2]+'88',label.replace('q92','q96'),label+'0',label.replace(tag,'backdeep')):
                    reject(p.extra.parse,wrong)
            p.check(m,r,v,a)
            for k in ('parent','initial_lr','initial_risk','age','clock','copies','entropy_off','entropy_on','dataset'):
                reject(p.check,m,dict(r,**{k:None}),v,a)
            for alt in p.METHOD:
                if alt!=m:
                    reject(p.check,m,r,prev['training'][alt],a)


def synthetic():
    slots=np.tile([2,2,4,6,7,7,7,8],(5,5,1))
    cells=np.random.default_rng(512).integers(0,6,(7,4,*slots.shape))
    for t in cells:
        p.tables(t)
    got=compare(cells,slots,100)
    # Independent direct resampling of whole slots, including their multiplicity.
    y=np.stack([cells==0,(cells==0)|(cells>=4)],axis=-1)
    rand=np.random.default_rng(SEED)
    out=np.zeros((100,7,4,2))
    for b in range(5):
        for i in range(5):
            ids=slots[b,i]
            u=np.unique(ids)
            for j,sample in enumerate(rand.choice(u,size=(100,len(u)))):
                idx=np.concatenate([np.flatnonzero(ids==s) for s in sample])
                out[j]+=y[:,:,b,i][:,:,idx].mean(2)*4
    def direct(r):
        z={}
        for j,name in enumerate(['success','fewer_force']):
            v=r[...,j]
            for label,c in [('late',[0,0,.25,.25,.25,.25,0]),('change',[-.5,-.5,.25,.25,.25,.25,0]),
                            ('six',[0,0,0,0,0,0,1])]:
                for pair,w in [('XA_A',[0,-1,0,1]),('XR_DR',[-1,0,1,0]),('XA_XR',[0,0,-1,1]),
                               ('A_DR',[-1,1,0,0]),('interaction',[1,-1,-1,1])]:
                    z[label+'_'+name+'_'+pair]=(v@w)@np.asarray(c)
        return z
    q=direct(y.mean((2,3,4))*100)
    test=intervals(q,direct(out),tuple(q))
    assert got['family']==30
    for k in q:
        for term in ['pp','se','joint']:
            np.testing.assert_allclose(test['items'][k][term],got['items'][k][term],atol=1e-11)
    assert ARMS==('DR','A','XR','XA')
    # Repeated wins when force is replaced by timeout cannot pass the success criterion.
    idem=np.full((7,4,5,5,8),2,dtype=int)
    idem[:,3]=5
    e=compare(idem,slots,100)
    assert not e['sustained'] and not e['both'] and not e['growing']


if __name__=='__main__':
    torch.set_num_threads(2)
    parents()
    synthetic()
    if len(sys.argv)>1:
        root=Path(sys.argv[1])
        native=p.f.report('sevenPoint92.json')
        for m in ('DR','A'):
            n=p.normal.key(88,p.METHOD[m],92)
            meta={'training':{m:native['training'][n]}}
            files={}
            key,path,_,e=p.source(root,m,92,files,meta)
            print(m,key,path.name,e['source_sha'][:8])
    print('passed both controls and 30 direct paired checks')
