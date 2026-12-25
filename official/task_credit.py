"""Recompute the five contributions to global centered gradient variance from signed fork records."""
from pathlib import Path
import sys,json
import numpy as np
import torch
from stream_read import inputs,locate,unit,sha,FIRST,STOP,END,FULL,BANK,check,score_table,parent_risk,REFERENCE
from stream_evidence import reference
from stream_order import CLOCK
from fixed_laws import read,valid,OLD,NEW,SLOT
from capacity_report import CODE as RISK,CENTER,MODEL,LOG
from proposal_report import CODE as TEN
from cut_report import CODE as SLOT_CODE,TRIAL
from fixed_five import TASKS

VERSIONS={'current':(27,15100,'capacity76formal',RISK,OLD),
          'ten':(29,17100,'proposal76formal',TEN,NEW),
          'slot':(32,20100,'cut80formal',SLOT_CODE,SLOT)}
CAPS=(4,8,16,32)


def compact(z):
    assert z.shape[-2:]==(5,21) and np.isfinite(z).all()
    x=z.sum(-2)
    return np.concatenate([x[...,:5],x[...,5:].reshape(*x.shape[:-1],4,4)[...,1:].reshape(*x.shape[:-1],12)],axis=-1)


def block(r,f,j):
    a=np.zeros((5,21),dtype=np.float64)
    q=f['reference']
    base=reference(r,q,j)
    mask=j.on_pool&j.window
    a[:,4]=np.bincount(j.task[j.slot[mask]],minlength=5)
    assert a[:,4].sum()==r['births']
    tasks=j.task[q['slot'].numpy()]
    np.add.at(a[:,:4],tasks,np.column_stack([np.ones(len(tasks)),q['steps'].numpy(),q['values'].numpy()]))
    np.testing.assert_allclose(a[:,:4].sum(0),base,rtol=1.e-11,atol=1.e-8)
    cursor=0
    seen=[set() for _ in CAPS]
    panels=[z for z in f['panels'] if z['t']>=FIRST]
    assert [z['t'] for z in panels]==list(CLOCK)
    for z in panels:
        t=z['t']
        assert z['offset']==cursor and FIRST<=t<STOP
        src,dst=[z[k].numpy().astype(np.int64) for k in ('src','dst')]
        sel=z['use'].numpy()
        k=len(src)
        assert sel.shape==(k,4) and sel.dtype==np.bool_ and sel.any(1).all()
        assert np.isin(src,j.pool).all() and len(dst)==len(src)==len(np.unique(src))
        first=j.at(t,src)
        second=j.at(t,dst)
        task=j.task[j.slot[first]]
        age=t-j.start[first]
        np.testing.assert_array_equal(age,z['ages'])
        assert ((age>=8)&(age<=128)).all()
        step=np.stack([j.end[first],j.end[second]],1)-t
        assert (step>0).all() and (step+age[:,None]<=350).all()
        np.testing.assert_array_equal(step,f['steps'][cursor:cursor+k])
        g=f['gain'][cursor:cursor+k].numpy()
        assert g.shape==(k,2) and np.isfinite(g).all()
        y=np.column_stack((np.ones(k),step.mean(1),g))
        for c,flag in enumerate(sel.T):
            ids=first[flag]
            assert len(ids)<=CAPS[c] and seen[c].isdisjoint(ids)
            seen[c].update(ids)
            np.add.at(a[:,5+c*4:9+c*4],task[flag],y[flag])
        cursor+=k
    assert cursor==len(f['gain'])==r['union']
    assert a[:,5::4].sum(0).tolist()==[len(v) for v in seen]==r['counts']
    return a


def extract(root,work):
    material,seen,law,_=inputs(root,work)
    p,q=score_table(check(root,BANK)['cells'],parent_risk(root,'growplain',REFERENCE)['scores'])
    valid(q.numpy(),OLD)
    return material,seen,law,p.numpy()


def run(jobs,root,work,name,pin):
    v,start,stem,code,actual=VERSIONS[name]
    d=work/(stem+'.json')
    assert sha(d)==pin
    obj=json.loads(d.read_bytes())
    assert obj['mode']=='formal' and obj['source']=='new8' and obj['early']==8 and obj['version']==code
    assert obj['refit']==LOG and obj['center']['sha']==CENTER and obj['decision']==TRIAL
    assert obj['arms']==[f'cap{k}' for k in CAPS] and obj['count']==288 and len(obj['records'])==576
    assert obj['window']==[FIRST,STOP] and obj['horizon']==END and obj.get('actual',OLD)==actual
    material,seen,law,p=extract(root,work)
    if name!='current':
        q=read(work,name)
        cdf=q.cumsum()
        cdf[-1]=1.
        law=(cdf,(p/q).astype(np.float32),law[2])
    a=[]
    for seg,label in enumerate(('First','Second','Third')):
        folder,cards=locate(jobs,'Judge',label,96,'fz'+str(v),code)
        for i in range(seg*96,(seg+1)*96):
            pair=[]
            for rank in (0,1):
                r,f,j,rec=unit(folder,i+start,rank,'judge',law,material,seen,cards)
                assert r['decision']==TRIAL and r['center']==CENTER and r['refit']==MODEL
                orig=obj['records'][2*i+rank]
                assert all(orig[k]==value for k,value in rec.items())
                assert r['counts']==orig['counts'] and r['refs']==orig['reference']
                pair.append(block(r,f,j))
            total=np.sum(pair,axis=0)
            np.testing.assert_allclose(compact(total),obj['measure'][i],rtol=1.e-10,atol=1.e-8)
            a.append(total)
        print(name,label,'checked',file=sys.stderr,flush=True)
    assert len(a)==288 and sha(d)==pin
    return dict(law=name,actual=actual,source=pin,version=code,center=CENTER,decision=TRIAL,
                tasks=list(TASKS),caps=CAPS,data=np.stack(a).tolist())


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(*map(Path,sys.argv[1:4]),*sys.argv[4:]),allow_nan=False))
