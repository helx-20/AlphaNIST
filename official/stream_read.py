"""Independent reconstruction of new births, reference durations and split times from the reset log."""
from pathlib import Path
import json
import numpy as np
import torch
from cycle_fit import read,PREFIX
from early_report import FITTED,FIT_LOG,FIRST as PRIOR,PIN,load_frozen,POLICY,LAW,NETS,RISK,sha
from grow_source import parent_risk,check_law
from more_plan import REFERENCE
from pool_catalog import check,score_table
from pool_runtime import BANK
from stream_order import FIRST,STOP,END,REF,FULL,ROOM
from target_training import fingerprint

CODE='2330a66d39d2cee3b86f6182212f7316234bdf3605ed4c42dc46421d497c5fe7'
VERSION='fz20'


def locate(jobs,kind,label,n,version=VERSION,code=CODE,*,prefix=PREFIX):
    tag='Fz'+kind+label+version
    job=jobs/tag
    log=jobs.parent/'NIST-official'
    assert sha(job/'freeze.sha')==code and (log/(tag+'.out')).read_text().endswith('DONE\n')
    text=(log/(tag+'.log')).read_text()
    assert text.count('FROZEN_END ')==2 and text.count('FROZEN_BLOCK ')==2*n and 'SOLVER_FAULT' not in text
    cards=[(g,g+1) for g in range(0,8,2) if f'HOST_RUN {tag} {g} {g+1} 2b21af59b17d7dd645db68b61eb457d396cfbf9f ' in text]
    assert len(cards)==1
    root=job/prefix
    for pattern in ['fit-*.pt','block-*.json']:
        assert len(list(root.glob(pattern)))==2*n
    return root,cards[0]


def inputs(root,work):
    src=work/'centers76-fz9.pt'
    assert sha(src)==PIN and sha(work/'head76formal.json')==PRIOR and sha(work/'forkfit76.json')==FIT_LOG
    original=torch.load(src,map_location='cpu',weights_only=True)
    head=load_frozen(work/'forkhead76.pt',FITTED,'cpu')
    assert (head['actor'],head['law'],head['risk'],head['nets'],head['pin'])==(POLICY,LAW,RISK,NETS,PIN)
    seen={r['random'] for r in original['raw']}
    seen.update(x['random'] for x in json.loads((work/'head76formal.json').read_bytes())['raw'])
    seen.update(x['rng'] for x in json.loads((work/'forkfit76.json').read_bytes())['rows'])
    assert len(seen)==288
    cells=check(root,BANK)['cells']
    state=parent_risk(root,'growplain',REFERENCE)
    p,q=score_table(cells,state['scores'])
    w=(p/q).float()
    check_law('growplain',p,q,w)
    cdf=q.cumsum(0).numpy()
    cdf[-1]=1.
    return original['material'],seen,(cdf,w.numpy(),cells.numpy()%5),head


class Journal:
    """Search independent per-lane birth streams, including terminal resets after the last action."""
    def __init__(self,z,law):
        cdf,self.weight,self.task=law
        pair=z['resets'].numpy().astype(np.int64)
        u=z['uniforms'].numpy()
        assert u.shape==(len(pair),) and u.dtype==np.float64 and (u>=0).all() and (u<1).all()
        np.testing.assert_array_equal(np.searchsorted(cdf,u,side='right'),pair[:,1])
        birth,lane=np.divmod(pair[:,0],FULL)
        assert (birth>=0).all() and (birth<=END).all() and (np.diff(birth)>=0).all()
        self.count=len(birth)
        self.key=lane*(END+1)+birth
        seq=self.key.argsort(kind='stable')
        self.key=self.key[seq]
        assert (np.diff(self.key)>0).all()
        self.start=birth[seq]
        self.lane=lane[seq]
        self.slot=pair[seq,1]
        np.testing.assert_array_equal(self.lane[self.start==0],np.arange(FULL))
        self.end=np.r_[self.start[1:],0]
        self.end[self.end==0]=END+1
        assert (self.end>self.start).all()
        self.window=(self.start>=FIRST)&(self.start<STOP)
        self.order=z['order'].numpy()
        np.testing.assert_array_equal(np.sort(self.order),np.arange(FULL))
        self.ref=self.order[:REF]
        self.pool=np.sort(self.order[REF+ROOM:])
        self.pos=np.empty(FULL,np.int64)
        self.pos[self.order]=np.arange(FULL)
        self.on_ref=self.pos[self.lane]<REF
        self.on_pool=self.pos[self.lane]>=REF+ROOM
        first=self.slot[self.start==0]
        np.testing.assert_array_equal(self.weight[first],z['origin'].numpy())
        np.testing.assert_array_equal(self.task[first],z['initial_task'].numpy())

    def at(self,t,lanes):
        a=np.searchsorted(self.key,lanes*(END+1)+t,side='right')-1
        assert np.array_equal(self.lane[a],lanes) and (self.start[a]<=t).all() and (self.end[a]>t).all()
        return a

    def clocks(self,mask):
        dt=self.end[mask]-self.start[mask]
        assert (self.end[mask]<=END).all() and (dt>=1).all() and (dt<=350).all()
        return dt


def unit(folder,index,rank,kind,law,material,seen,cards,*,identity=(POLICY,NETS,LAW,RISK)):
    r,h=read(folder,index,rank,kind,identity=identity)
    assert r['material']==material[rank] and r['head']==FITTED and r['calibration']==PIN
    assert r['random'] not in seen and len(r['initial'])==len(r['random'])==64
    seen.add(r['random'])
    path=folder/f'fit-{index}-{rank}.pt'
    assert sha(path)==r['file']
    z=torch.load(path,map_location='cpu',weights_only=True)
    assert r['assignment']==fingerprint([z['order'],z['origin'],z['initial_task']])
    assert z['rng'][0]==r['random'] and len(set(z['rng']+[r['end']]))==1+END//32
    journal=Journal(z,law)
    assert r['drawn']==journal.count
    record=dict(index=index,rank=rank,gpu=cards[rank],sha=h,file=r['file'],rng=r['random'],
                initial=r['initial'],new=r['births'],draws=r['drawn'])
    return r,z,journal,record
