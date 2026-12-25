"""Rebuild each proposal and read only the held-out reference cohorts after the two primary audits."""
import json,sys
from pathlib import Path
import numpy as np
import torch

from stream_read import POLICY,NETS,LAW,RISK,PIN,FITTED,inputs,locate,unit,score_table,parent_risk,BANK,REFERENCE,check
from stream_evidence import reference
from capacity_report import MODEL,CENTER
from proposal_report import independently_flatten,Transport
from proposal_draw import NEW,OLD,stamp,evidence
from ten_reference import project,summarize,SOURCES,WIDTH,LAWS

TRIAL='8fc39ccbd098bc354e31af653f437e89cdedb2fe27ace21436072d48aec8fff8'
GATE='4f48573e8a609015b24c535b7f6a69519e93d16263a063c0c59da34b700273da'
RUN={
 'boundary':(24100,24910,640,384,128,'fz38','daf748669f0583ead836eb86e04e9c2cb0dffcc10ee0426d2d4924ecb797ae49'),
 'control':(25100,25910,256,416,32,'fz39','d7046a062bffb453834d342eeef0de942c3c090df5fd53660001650f76ccff16')}


def restore(root,work):
    material,seen,oldlaw,_=inputs(root,work)
    cells=check(root,BANK)['cells']
    p,r=score_table(cells,parent_risk(root,'growplain',REFERENCE)['scores'])
    r=r.numpy()
    assert stamp(r)==OLD
    np.testing.assert_array_equal(oldlaw[1],(p.numpy()/r).astype(np.float32))
    ten=independently_flatten(r,Transport(work,GATE,TRIAL).bins)
    assert stamp(ten)==NEW and len(r)==len(ten)==262144
    cdf=ten.cumsum()
    cdf[-1]=1.
    ratio=(p.numpy()/ten).astype(np.float32)
    np.testing.assert_allclose(np.bincount(oldlaw[2],weights=ratio*ten),.2,atol=1.e-8,rtol=0.)
    alt=np.stack([r/ten,1./(len(r)*ten)])
    np.testing.assert_allclose(alt@ten,[1.,1.],rtol=0.,atol=1.e-11)
    assert np.isfinite(alt).all() and alt.min()>0. and alt[1].max()<=2.+1.e-10
    return material,seen,(cdf,ratio,oldlaw[2]),alt


def metadata(a,mode,src):
    start,pilot,size,stop,cap,ident,code=RUN[src]
    assert a['mode']==mode and a['version']==code and a['source']=='new8'
    assert a['window']==[352,stop] and a['end']==768 and a['ref']==size and a['cap']==cap
    assert (a['policy'],a['nets'],a['table'],a['risk'],a['head'],a['pin'])==(POLICY,NETS,LAW,RISK,FITTED,PIN)
    assert a['gate']==GATE and a['decision']==TRIAL and a['refit']==MODEL
    assert a['center']['sha']==CENTER and a['original']==OLD and a['actual']==NEW
    assert len(a['records'])==2*a['count']
    if mode=='pilot':
        assert a['count']==4 and a['max_gap']<.001 and not a['prior']
        return 4,(('Pilot',pilot),),a['records']
    assert mode=='formal' and a['count']==288 and set(a['prior'])=={'pilot','fit'}
    assert all(len(a['prior'][k])==64 for k in ('pilot','fit'))
    return 96,(('Second',start+96),('Third',start+192)),a['records'][192:]


def row(src,record,r,z,j,alt):
    _,_,size,stop,*_=RUN[src]
    j.ref=j.order[:size]
    j.on_ref=j.pos[j.lane]<size
    ref=z['reference']
    reference(r,ref,j)
    mask=ref['birth'].numpy()<stop
    assert (ref['birth'].numpy()>=352).all()
    slots=ref['slot'].numpy()[mask]
    t=ref['steps'].numpy()[mask]
    g=ref['values'].numpy()[mask]
    births=int((j.on_pool&(j.start>=352)&(j.start<stop)).sum())
    assert record['reference']==len(t)
    assert record['new']==int((j.window&j.on_pool).sum())
    state=None
    extra=[]
    if src=='control':
        assert record['births']==births and mask.all()
        gram=z['comparison']['reference'].numpy()
        assert gram.shape==(len(g),2,3,3)
        np.testing.assert_array_equal(gram,gram.swapaxes(-2,-1))
        np.testing.assert_allclose(gram[:,:,0,0],g,rtol=1.e-10,atol=1.e-10)
        state=np.einsum('i,naij,j->na',np.array([1.,0.,-1.]),gram,np.array([1.,0.,-1.]))
        extra=gram.sum(0).ravel()
    else:
        assert record['starts']==births and record['total']==r['refs']
    u=alt[:,slots]
    out,limits=project(t,g,state,*u)
    return np.r_[len(t),t.sum(),g.sum(0),u[1]@t,(g/u[1,:,None]).sum(0),births,extra],out,limits


def check_costs(src,held,costs,mode):
    if src=='boundary':
        if mode=='pilot':
            return
        assert held['stats']['valid']
        for name in 'ABE':
            np.testing.assert_allclose(costs[name],held['stats']['detail'][name]['J'],rtol=1.e-11)
        old=held['stats']['uniform']
    else:
        for name in ('N0','N1','B0','B1'):
            np.testing.assert_allclose(costs[name],held['costs'][name],rtol=1.e-11)
        old=held['uniform']
    np.testing.assert_allclose(costs['reference_N'][1],old,rtol=1.e-11)


def read(root,jobs,work,mode,signatures):
    assert mode in ('pilot','formal') and len(signatures)==2
    material,seen,law,alt=restore(root,work)
    tables={}
    reports={}
    summary={}
    initial=set()
    for src,h in zip(SOURCES,signatures,strict=True):
        a=evidence(work/f'{src}76{mode}.json',h)
        n,phases,records=metadata(a,mode,src)
        label,code=RUN[src][-2:]
        x=np.asarray(a['held']['measure'])
        assert x.shape==(n*len(phases),WIDTH[src])
        assert len(records)==2*len(x)
        y=[]
        bounds=[]
        for part,start in phases:
            folder,cards=locate(jobs,'Judge',part,n,label,code)
            for index in range(start,start+n):
                b=[]
                m=[]
                for rank in (0,1):
                    r,z,j,rec=unit(folder,index,rank,'judge',law,material,seen,cards)
                    assert r['backward']=='highest' and r['center']==CENTER and r['decision']==TRIAL
                    assert r['refit']==MODEL and r['source']=='new8' and r['proposal']['new']==NEW
                    assert r['initial'] not in initial
                    initial.add(r['initial'])
                    old=records[2*len(y)+rank]
                    assert all(old[k]==v for k,v in rec.items())
                    if src=='control':
                        assert z['control_pin']==('synthetic' if mode=='pilot' else a['prior']['fit'])
                    primary,result,limits=row(src,old,r,z,j,alt)
                    b.append(primary)
                    m.append(result)
                    bounds.append(limits)
                check=np.sum(b,0)
                np.testing.assert_allclose(check,x[len(y),:len(check)],rtol=1.e-10,atol=1.e-8)
                y.append(np.r_[x[len(y)],np.sum(m,0)])
        tables[src]=np.asarray(y)
        ell=np.stack(bounds)
        ranges=np.column_stack((ell[:,:,0].min(0),ell[:,:,1].max(0)))
        assert ranges.shape==(2,2) and (ranges>0).all()
        reports[src]=dict(sha=h,version=code,ranges=dict(zip(LAWS,ranges.tolist())),rows=tables[src].tolist())
        summary[src]=a['held']
    aggregate,stats=summarize(tables,mode=='formal')
    for src in SOURCES:
        merged=aggregate[src]
        assert (merged['reference'],merged['births'])==(summary[src]['reference'],summary[src]['openings'])
        check_costs(src,summary[src],merged['costs'],mode)
    return dict(mode=mode,actual=NEW,risk=OLD,decision=TRIAL,gate=GATE,model=POLICY,center=CENTER,
                records=reports,summary=aggregate,stats=stats,initials=len(initial))


if __name__=='__main__':
    torch.set_num_threads(2)
    root,jobs,work=map(Path,sys.argv[1:4])
    print(json.dumps(read(root,jobs,work,sys.argv[4],sys.argv[5:]),indent=1,allow_nan=False))
