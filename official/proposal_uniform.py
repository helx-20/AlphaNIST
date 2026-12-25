"""Reuse the full direct-simulation auditor. Only extra reference aggregates leave this program."""
import json,sys
from pathlib import Path

import torch
import numpy as np
from proposal_report import (Transport,audit,independently_flatten,check,BANK,score_table,
                             parent_risk,REFERENCE,OLD,NEW,stamp,evidence)
from proposal_uniform_stats import reverse,concentration,old_row,analyze,describe,NAMES

GATE='4f48573e8a609015b24c535b7f6a69519e93d16263a063c0c59da34b700273da'
TRIAL='8fc39ccbd098bc354e31af653f437e89cdedb2fe27ace21436072d48aec8fff8'


class Uniform(Transport):
    def __init__(self,work):
        super().__init__(work,GATE,TRIAL)
        self.rows=[]
        self.ratios=[]

    def prepare(self,root,work,seen,law,center,source,names,material):
        result=super().prepare(root,work,seen,law,center,source,names,material)
        _,old=score_table(check(root,BANK)['cells'],parent_risk(root,'growplain',REFERENCE)['scores'])
        self.q=independently_flatten(old.numpy(),self.bins)
        assert stamp(self.q)==NEW and len(self.q)==262144 and stamp(old.numpy())==OLD
        np.testing.assert_array_equal(self.q.cumsum()[:-1],result[0][:-1])
        return result

    def add(self,r,z,j,summary):
        super().add(r,z,j,summary)
        x=z['reference']
        a,b=reverse(self.q,x['slot'].numpy(),x['steps'].numpy(),x['values'].numpy())
        self.rows.append(a)
        self.ratios.append(b)

    def extra(self,base):
        n=base['count']
        assert len(self.rows)==len(self.ratios)==2*n==len(base['records'])
        assert [len(x) for x in self.rows]==[i['reference'] for i in base['records']]
        sums=np.stack([x.sum(0) for x in self.rows]).reshape(n,2,3).sum(1)
        info=concentration(np.concatenate(self.rows),np.concatenate(self.ratios))
        assert info['n']==base['detail']['reference']
        t=np.column_stack((np.asarray(base['measure'])[:,:4],sums))
        np.testing.assert_array_equal(t[:,0],np.array([len(x) for x in self.rows]).reshape(n,2).sum(1))
        np.testing.assert_allclose(t[:,4:].sum(0),[i['sum'] for i in info['contributions']],rtol=1.e-10)
        return t,info


def run(jobs,root,work,mode,sig):
    state=Uniform(work)
    d=evidence(work/'moment76both.json',GATE)
    assert tuple(d['names'])==NAMES
    baseline=evidence(work/('proposal76'+mode+'.json'),sig)
    fresh=audit(jobs,root,work,mode,TRIAL,transport=state)
    assert json.loads(json.dumps(fresh,allow_nan=False))==baseline
    assert baseline['mode']==mode and (mode,baseline['count']) in (('pilot',4),('formal',288))
    assert baseline['gate']==GATE and baseline['center']['sha']==d['center']
    direct,info=state.extra(baseline)
    t={s:old_row(d['data'][s]) for s in ('review','holdout')}
    t['direct']=direct
    return dict(mode=mode,gate=GATE,source=sig,policy=baseline['policy'],old=OLD,new=NEW,
                minimum=float(state.q.min()*len(state.q)),maximum=float(state.q.max()*len(state.q)),
                reference=info,totals=direct.tolist(),summary={k:describe(v) for k,v in t.items()},
                stats=analyze(t) if mode=='formal' else None)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(*map(Path,sys.argv[1:4]),*sys.argv[4:]),allow_nan=False,indent=1))
