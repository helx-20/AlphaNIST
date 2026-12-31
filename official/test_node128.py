"""Independently resample synthetic slots and check the four training lineage bindings."""
from pathlib import Path
import numpy as np
import sys,json,subprocess
import torch
import node128_panel as p
import node128_source as lib
from node128_stats import effects,compare,SEED,ARMS
from probe_stats import intervals

def reject(fn,*args):
    try:
        fn(*args)
    except (AssertionError,KeyError):
        return
    raise AssertionError('mismatch accepted')


def parents(root):
    prev=p.verify_reasons(p.f.report('flexPoint88.json'))
    for m,t in p.METHOD.items():
        for a in p.AGES:
            label=lib.key(88,t,a)
            assert lib.parse(label)==(88,t,a)
            assert [lib.device(label,s) for s in p.BANKS]==[0,0,1,0,1]
            for bad in ('q'+label[1:],label+'0',label.replace('j92','j96'),label[:-2]+'93'):
                reject(lib.parse,bad)
        code=lib.origin(t)
        record=json.loads((p.f.HERE/code.bags.names(t,88)[0]).read_bytes())
        assert record['actor']==prev['training'][m]['sha']
        expected=lib.digest(p.f.HERE/code.bags.names(t,88)[0])
        resp=json.loads(subprocess.check_output([sys.executable,lib.__file__,'probe',str(root),label]))
        assert resp[0]=='growplain' and resp[1]==[89000,90000,91000,92000] and resp[2]==expected

def synthetic():
    slots=np.tile([2,2,4,6,7,7,7,8],(5,5,1))
    cells=np.random.default_rng(512).integers(0,6,(4,4,*slots.shape))
    for t in cells:
        p.tables(t)
    got=compare(cells,slots,100)
    # Independent direct resampling of whole slots, including their multiplicity.
    y=np.stack([cells==0,(cells==0)|(cells>=4)],axis=-1)
    rand=np.random.default_rng(SEED)
    out=np.zeros((100,4,4,2))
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
            for label,c in [('late',[.25]*4)]:
                for pair,w in [('XA_A',[0,-1,0,1]),('XR_DR',[-1,0,1,0]),('XA_XR',[0,0,-1,1]),
                               ('A_DR',[-1,1,0,0]),('interaction',[1,-1,-1,1])]:
                    z[label+'_'+name+'_'+pair]=(v@w)@np.asarray(c)
        return z
    q=direct(y.mean((2,3,4))*100)
    test=intervals(q,direct(out),tuple(q))
    assert got['family']==10
    for k in q:
        for term in ['pp','se','joint']:
            np.testing.assert_allclose(test['items'][k][term],got['items'][k][term],atol=1e-11)
    assert ARMS==('DR','A','XR','XA')
    # Repeated wins when force is replaced by timeout cannot pass the success criterion.
    idem=np.full((4,4,5,5,8),2,dtype=int)
    idem[:,3]=5
    e=compare(idem,slots,100)
    assert not e['sustained'] and not e['both']


if __name__=='__main__':
    torch.set_num_threads(2)
    synthetic()
    parents(Path(sys.argv[1]))
    print('All four 88k source chains, bank maps, invalid labels and ten paired contrasts passed')
