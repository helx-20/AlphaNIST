"""Reconstruct both reset laws and mirror schedules; retain per-batch uniform moments."""
from pathlib import Path
import json
import sys
import torch
import numpy as np
from mirror_report import run
from mirror_tables import blocks_for
from mirror_table_stats import unpack
from fork_total import transport
from proposal_draw import NEW,FIRST,OLD,stamp
from cut_draw import GATE,SLOT,FIT,REVIEW
from cut_report import Tables,TRIAL
from capacity_order import NAMES as ORIGINAL

CODE='321fe2ad9c4b3b050af22fe354e5f88e79a998c0f8403adebed4e33689e5357e'
PINS={'ten':('fz41',NEW),'slot':('fz42',SLOT)}


class Reset:
    def __init__(self,work,kind,prior):
        self.kind=kind
        self.identifier,self.actual=PINS[kind]
        self.code=CODE
        self.label=f'mirror{kind}76pilot.json'
        self.prior=prior
        self.parts,self.pilot=blocks_for(kind=='slot')
        self.law=Tables(work)
        self.law.actual=self.actual
        self.ref=[]
        self.limits=[]
        self.discarded=[]

    def prepare(self,root,work,seen,law,center,source,material):
        updated=self.law.prepare(root,work,seen,law,center,source,ORIGINAL,material)
        assert stamp(self.law.q)==self.actual
        self.initial=self.law.initial
        assert len(self.initial)==1152
        return updated

    def check_pilot(self,a,sha):
        assert sha==self.prior
        assert a['actual']==self.actual and a['proposal_name']==self.kind
        assert a['gate']==GATE and a['identifier']==self.identifier
        assert [r['index'] for r in a['records']]==[i for i in range(self.pilot,self.pilot+4) for j in (0,1)]
        self.initial.update(r['initial'] for r in a['records'])
        assert len(self.initial)==1160

    def add(self,r,z,j,q):
        assert r['initial'] not in self.initial
        self.initial.add(r['initial'])
        d=r['proposal']['discarded']
        assert isinstance(d,int) and 0<=d<65536
        expected=dict(old=OLD,new=self.actual,baseline=FIRST,gate=GATE,discarded=d)
        if self.kind=='slot':
            expected.update(deciles=NEW,fit=FIT,review=REVIEW)
        assert r['proposal']==expected
        self.discarded.append(d)
        ref=z['reference']
        slots=ref['slot'].numpy()
        assert len(slots)==q['base'][0]
        np.testing.assert_array_equal(ref['weight'].numpy(),j.weight[slots])
        v,lims=transport(ref,self.law.q)
        self.ref.append(v)
        self.limits.append(lims)

    def finish(self,result):
        n=result['count']
        assert len(self.ref)==2*n
        y=np.stack(self.ref).reshape(n,2,5).sum(1)
        x=unpack(result['measure'],y)
        assert int(x[:,0].sum())==result['detail']['reference']
        assert int(x[:,4].sum())==result['detail']['openings']
        lo,hi=np.array(self.limits).T
        result.update(original=OLD,actual=self.actual,identifier=self.identifier,gate=GATE,
                      proposal_name=self.kind,discarded=self.discarded,ratio=[float(lo.min()),float(hi.max())],
                      uniform=y.tolist())


def read(jobs,root,work,kind,mode,prior):
    assert mode in ('pilot','formal') and kind in PINS
    assert prior=='-' if mode=='pilot' else len(prior)==64
    return run(jobs,root,work,mode,TRIAL,transport=Reset(work,kind,prior))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(read(*map(Path,sys.argv[1:4]),*sys.argv[4:]),allow_nan=False,indent=1))
