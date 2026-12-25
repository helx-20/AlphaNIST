"""Use the standard frozen evidence replay, with separate RNG ledgers for two actual proposals."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from stream_report import include
from proposal_report import (Transport,audit,OLD,NEW,FIRST,evidence,stamp,check,BANK,score_table,
                             parent_risk,REFERENCE,independently_flatten)
from cut_draw import FIT,REVIEW,SLOT,GATE,FORMAL,PILOT,probabilities
from cut_edges import pair,summarize
from cut_stats import compare
from slot_score import ORDER,evaluate,inference

CODE='1b658cadb36051aea23900efc73317da7387bf981e92bb9cd42fdfb2730369d4'
TRIAL='8fc39ccbd098bc354e31af653f437e89cdedb2fe27ace21436072d48aec8fff8'
PROBE='c5db0a0c9de284f08b21ee0ba3d4ba92d7ee8cbaec9c7b93f981c697f4d3bd56'


class Tables(Transport):
    actual=NEW

    def __init__(self,work):
        super().__init__(work,GATE,TRIAL)
        self.refs=[]

    def prepare(self,root,work,seen,law,center,source,names,material):
        ten=super().prepare(root,work,seen,law,center,source,names,material)
        p,old=score_table(check(root,BANK)['cells'],parent_risk(root,'growplain',REFERENCE)['scores'])
        old=old.numpy()
        dec=independently_flatten(old,self.bins)
        assert stamp(old)==OLD and stamp(dec)==NEW
        np.testing.assert_array_equal(ten[0][:-1],dec.cumsum()[:-1])
        self.tables=dict(slot=probabilities(work,dec),deciles=dec,
                         uniform=np.full(len(old),1./len(old)),original=old)
        assert tuple(self.tables)==ORDER
        q=self.tables['slot' if self.actual==SLOT else 'deciles']
        assert stamp(q)==self.actual
        self.q=q
        cdf=q.cumsum()
        cdf[-1]=1.
        ratio=(p.numpy()/q).astype(np.float32)
        assert ratio.max()<=2.09608 and (np.diff(cdf)>0.).all()
        np.testing.assert_allclose(np.bincount(law[2],weights=ratio*q),.2,rtol=0.,atol=1.e-8)
        return cdf,ratio,law[2]

    def add(self,r,z,j,summary):
        super().add(r,z,j,summary)
        self.refs.append(z['reference'])

    def counters(self,base):
        assert base['mode']=='formal' and base['count']==288 and len(self.refs)==576
        block=np.repeat(np.arange(576)//2,[len(z['steps']) for z in self.refs])
        x={name:np.concatenate([z[name].numpy() for z in self.refs]) for name in ('slot','steps','values')}
        rows,desc=evaluate(dict(block=block,**x),self.q,self.tables)
        k=1 if self.actual==SLOT else 4
        record=np.asarray(base['measure'])
        np.testing.assert_array_equal(record[:,0],rows[:,0])
        np.testing.assert_allclose(record[:,1:4],rows[:,k:k+3],rtol=1.e-10,atol=1.e-9)
        assert len(block)==base['detail']['reference']
        return dict(columns=ORDER,actual=self.actual,reference=len(block),table=SLOT,fit=FIT,review=REVIEW,
                    totals=rows.tolist(),diagnostic=desc)


def ten_replay(jobs,root,work,sig):
    state=Tables(work)
    old=evidence(work/'proposal76formal.json',sig)
    assert old['trial']==PROBE and old['mode']=='formal'
    run=audit(jobs,root,work,'formal',TRIAL,transport=state)
    assert json.loads(json.dumps(run,allow_nan=False))==old
    return dict(source=sig,**state.counters(old))


class Cut(Tables):
    identifier='fz32'
    code=CODE
    parts=FORMAL
    pilot=PILOT
    label='cut80pilot.json'
    actual=SLOT

    def __init__(self,work,mode,sig,raw):
        super().__init__(work)
        self.edge=[]
        self.ten=None
        self.audit_sha=sig
        self.original_sha=raw
        if mode=='formal':
            self.ten=evidence(work/'cutTen80.json',sig)
            self.b=evidence(work/'proposal76formal.json',raw)
            assert self.ten['source']==raw and self.b['trial']==PROBE
            assert (self.ten['fit'],self.ten['review'],self.ten['table'],self.ten['actual'])==(FIT,REVIEW,SLOT,NEW)
            assert tuple(self.ten['columns'])==ORDER and self.ten['reference']==self.b['detail']['reference']
        else:
            assert mode=='pilot' and sig==raw=='-'

    def prepare(self,root,work,seen,law,center,source,names,material):
        q=super().prepare(root,work,seen,law,center,source,names,material)
        if self.ten:
            for other,n in ((evidence(work/'proposal76pilot.json',PROBE),8),(self.b,576)):
                assert other['center']==center and other['actual']==NEW and other['version']==Transport.code
                assert other['backward']=='highest' and other['gate']==GATE
                assert other['source']==source and other['decision']==TRIAL
                include(seen,other['records'],n)
                before=len(self.initial)
                self.initial.update(r['initial'] for r in other['records'])
                assert len(self.initial)==before+n
        return q

    def check_pilot(self,x):
        assert x['gate']==GATE and x['actual']==SLOT and x['backward']=='highest'
        assert (x['original'],x['deciles'],x['slot_fit'],x['slot_review'])==(OLD,NEW,FIT,REVIEW)
        before=len(self.initial)
        self.initial.update(r['initial'] for r in x['records'])
        assert len(self.initial)==before+8==1744

    def add(self,r,z,j,summary):
        assert r['backward']=='highest' and r['initial'] not in self.initial
        self.initial.add(r['initial'])
        d=r['proposal']['discarded']
        assert 0<=d<65536
        assert r['proposal']==dict(old=OLD,new=SLOT,deciles=NEW,gate=GATE,baseline=FIRST,
                                   fit=FIT,review=REVIEW,discarded=d)
        self.refs.append(z['reference'])
        self.edge.append(pair(z,summary))

    def finish(self,result):
        for k in ('policy','table','material','source','early','arms','nets','decision','center','risk',
                  'refit','holdout','window','times','checks','horizon'):
            assert json.loads(json.dumps(result[k]))==self.a[k],k
            if self.ten:
                assert self.a[k]==self.b[k],k
        x=np.asarray(result['measure'])
        a=np.asarray(self.a['measure'])
        edges,description=summarize(self.edge,a,x)
        result.update(backward='highest',actual=SLOT,original=OLD,deciles=NEW,gate=GATE,
                      slot_fit=FIT,slot_review=REVIEW,old_report=self.sources['holdout'],
                      edge_rows=edges.tolist(),release=description)
        if self.ten:
            own=self.counters(result)
            rows=dict(ten=self.ten['totals'],slot=own['totals'])
            paired=inference(rows,seed=8025124)
            unif=np.asarray(own['totals'])[:,7:10]
            stats=compare(a,self.b['measure'],x,unif,edges)
            result.update(ten_report=self.original_sha,ten_transport=self.audit_sha,transport=own,
                          stats=dict(paired=paired,**stats))
            if stats['short']['valid']:
                for cap,t in description.items():
                    for k,r in t['edge'].items():
                        u=stats['short']['rows'][f'{cap}_{k}_full']
                        np.testing.assert_allclose(r['relative'],[u[m]['value'] for m in ('raw','adam')],atol=1.e-11)
        return result


def main():
    jobs,root,work=map(Path,sys.argv[1:4])
    mode=sys.argv[4]
    if mode=='ten':
        return ten_replay(jobs,root,work,sys.argv[5])
    state=Cut(work,mode,*sys.argv[5:])
    return audit(jobs,root,work,mode,TRIAL,transport=state)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(main(),indent=1,allow_nan=False))
