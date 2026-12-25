"""Recheck the independent proposal simulation, including the full reset law and reverse transport."""
import json,sys
from pathlib import Path
import torch
import numpy as np
from capacity_report import run as audit, CODE as PREV, CENTER
from stream_read import BANK,parent_risk,score_table,check,REFERENCE,POLICY,LAW
from stream_report import include
from proposal_draw import OLD,NEW,FIRST,FORMAL,PILOT,evidence,eligible,stamp
from proposal_interaction import inference,ledger

CODE='5659720dcc110a881658c20ae5c3dbdd844837e74ce9acfd720b1c2afd1f7c27'


def independently_flatten(q,rows):
    # The certificate contains the largest probability in each ordered stratum.
    # Reconstruct bin membership from these endpoints instead of recomputing deciles.
    n=len(q)
    cuts=np.array([x['high'] for x in rows])
    assert np.all(np.diff(cuts)>0)
    b=np.searchsorted(cuts,q*n,side='left')
    assert b.max()==len(rows)-1 and q.min()>=.5/n
    z=np.empty_like(q)
    for i,row in enumerate(rows):
        mask=b==i
        assert mask.sum()==row['size'] and (q[mask]*n).min()==row['low'] and (q[mask]*n).max()==row['high']
        assert abs(q[mask].sum()-row['old'])<1.e-11
        # Match the actual two additions of the sampler to the last bit.
        h=np.full(int(mask.sum()),1./mask.sum())
        z[mask]=.5/n+h*(row['new']-.5/n*mask.sum())
        assert abs(z[mask].sum()-row['new'])<1.e-11
    assert z.min()>=.5/n and np.isclose(z.sum(),1.,rtol=0,atol=1.e-11)
    return z


class Transport:
    identifier='fz29'
    code=CODE
    parts=FORMAL
    pilot=PILOT
    label='proposal76pilot.json'

    def __init__(self,work,gate,decision):
        raw=evidence(work/'moment76review.json',FIRST)
        d=evidence(work/'moment76both.json',gate)
        self.bins=eligible(raw,d)
        self.gate=gate
        assert d['table']==LAW and d['center']==CENTER and d['policy']==POLICY
        assert d['data']['review']['sha']==decision
        self.sources={k:d['data'][k]['sha'] for k in ('fit','holdout')}
        self.tape=[]
        self.initial=set()

    def prepare(self,root,work,seen,law,center,source,names,material):
        assert source=='new8'
        stream=evidence(work/'stream76formal.json',self.sources['fit'])
        a=evidence(work/'capacity76formal.json',self.sources['holdout'])
        for other in (stream,a):
            assert other['mode']=='formal' and other['count']==288
            assert other['center']==center and other['table']==LAW and other['material']==json.loads(json.dumps(material))
            include(seen,other['records'],576)
            self.initial.update(u['initial'] for u in other['records'])
        assert len(self.initial)==1152
        assert a['source']==source and tuple(a['arms'])==names and a['version']==PREV
        assert (a['early'],a['policy'])==(8,POLICY)
        self.a=a
        bank=check(root,BANK)
        p,old=score_table(bank['cells'],parent_risk(root,'growplain',REFERENCE)['scores'])
        np.testing.assert_array_equal(law[1],(p/old).float().numpy())
        old=old.numpy()
        assert stamp(old)==OLD
        q=independently_flatten(old,self.bins)
        assert stamp(q)==NEW
        self.rev=old/q
        ratio=(p.numpy()/q).astype(np.float32)
        np.testing.assert_allclose(np.bincount(law[2],weights=ratio*q),.2,rtol=0,atol=1.e-8)
        assert ratio.max()<=2.09608
        cdf=q.cumsum()
        cdf[-1]=1.
        return cdf,ratio,law[2]

    def check_pilot(self,x):
        assert x['backward']=='highest'
        assert x['gate']==self.gate and x['actual']==NEW and x['original']==OLD
        self.initial.update(r['initial'] for r in x['records'])
        assert len(self.initial)==1160

    def add(self,r,z,j,summary):
        assert r.get('backward')=='highest'
        receipt=dict(old=OLD,new=NEW,baseline=FIRST,gate=self.gate)
        extra=r['proposal']
        assert 0<=extra['discarded']<65536 and extra==dict(receipt,discarded=extra['discarded'])
        assert r['initial'] not in self.initial
        self.initial.add(r['initial'])
        x=z['reference']
        self.tape.append(ledger(summary,x['slot'].numpy(),x['steps'].numpy(),x['values'].numpy(),self.rev))

    def finish(self,result):
        old=self.a
        for k in ('policy','table','material','source','early','arms','nets','decision','center','risk',
                  'refit','holdout','window','times','checks','horizon'):
            assert json.loads(json.dumps(result[k]))==old[k],k
        x=np.array(result['measure'])
        sums=np.stack(self.tape).reshape(len(x),2,5).sum(1)
        assert np.isfinite(sums).all() and np.all(sums[:,3:]>=0)
        result.update(backward='highest',actual=NEW,original=OLD,gate=self.gate,old_report=self.sources['holdout'],
                      reverse=sums.tolist())
        if result['mode']=='formal':
            assert len(x)==288
            result['stats']=inference(old['measure'],np.column_stack((x,sums)))
        return result


if __name__=='__main__':
    torch.set_num_threads(2)
    jobs,root,work=map(Path,sys.argv[1:4])
    mode,decision,gate=sys.argv[4:]
    state=Transport(work,gate,decision)
    print(json.dumps(audit(jobs,root,work,mode,decision,transport=state),indent=1,allow_nan=False))
