"""Read only fully checked two-card runs, rekey every reference episode and recompute its cost."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from stream_read import POLICY,NETS,LAW,RISK,PIN,FITTED,inputs,locate,unit,score_table,parent_risk,BANK,REFERENCE,check
from stream_evidence import reference
from capacity_report import MODEL,CENTER
from proposal_draw import OLD,evidence,stamp
from fork_total import transport,pack,infer,SOURCES

RUN={
 'loan':(23100,23910,128,384,('half','open','dense','large'),'fz36','d3f44dd6946ebf924314f6975f31265a5ccc1a28b1df154a6b1e8030cc588e4c'),
 'mirror':(21100,21910,256,416,('opposite','independent','ac'),'fz33','c46d21d84dd305ae27c0bedf495211fb464e7c3aba0c8036d2a12646b9e62ee7')}
TRIAL='8fc39ccbd098bc354e31af653f437e89cdedb2fe27ace21436072d48aec8fff8'


def read(root,jobs,work,mode,signatures):
    assert mode in ('pilot','formal') and len(signatures)==2
    mat,seen,law,_=inputs(root,work)
    cells=check(root,BANK)['cells']
    p,q=score_table(cells,parent_risk(root,'growplain',REFERENCE)['scores'])
    assert stamp(q.numpy())==OLD
    q=q.numpy()
    np.testing.assert_array_equal(law[1],(p.numpy()/q).astype(np.float32))
    assert np.isclose(q.sum(),1.,rtol=0.,atol=1.e-11) and len(q)==262144
    records={}
    first_obs=set()
    metrics=[]
    for name,h in zip(SOURCES,signatures,strict=True):
        a=evidence(work/f'{name}76{mode}.json',h)
        first,pilot,size,stop,arms,version,code=RUN[name]
        assert a['mode']==mode and a['version']==code and tuple(a['arms'])==arms
        assert a['window']==[352,stop] and a['reference_window']==[352,416]
        assert (a['policy'],a['nets'],a['table'],a['risk'],a['head'],a['pin'])==(POLICY,NETS,LAW,RISK,FITTED,PIN)
        assert a['center']['sha']==CENTER and a['decision']==TRIAL and a['source']=='new8' and a['early']==8
        n,seq=(4,[('Pilot',pilot)]) if mode=='pilot' else (96,[(k,first+j*96) for j,k in enumerate(('First','Second','Third'))])
        e=a['records']
        x=np.asarray(a['measure'])
        assert len(e)==2*a['count']==2*n*len(seq)==2*len(x)
        b=[]
        ranges=[]
        for label,start in seq:
            folder,gpus=locate(jobs,'Judge',label,n,version,code)
            for i in range(start,start+n):
                base=[]
                extra=[]
                for rank in (0,1):
                    r,z,j,rec=unit(folder,i,rank,'judge',law,mat,seen,gpus)
                    assert r['center']==CENTER and r['decision']==TRIAL and r['refit']==MODEL
                    assert r['initial'] not in first_obs
                    first_obs.add(r['initial'])
                    old=e[2*len(b)+rank]
                    assert all(old[k]==v for k,v in rec.items() if k!='new')
                    assert rec['new']==int((j.window&j.on_pool).sum())
                    new=int(((j.start>=352)&(j.start<stop)&j.on_pool).sum())
                    assert r.get('focus',rec['new'])==new==old['new']
                    assert r['refs']==old['reference']
                    j.ref=j.order[:size]
                    j.on_ref=j.pos[j.lane]<size
                    ref=z['reference']
                    base.append(np.r_[reference(r,ref,j),new])
                    aa,limits=transport(ref,q)
                    ranges.append(limits)
                    extra.append(aa)
                np.testing.assert_allclose(np.sum(base,0),x[len(b),:5],rtol=1.e-11,atol=1.e-9)
                b.append(np.sum(extra,0))
        lo,hi=np.asarray(ranges).T
        records[name]=dict(parent=h,measure=np.array(b).tolist(),min=float(lo.min()),max=float(hi.max()),
                           references=int(x[:,0].sum()),candidates=int(x[:,4].sum()))
        metrics.append(pack(name,x,b))
    return dict(mode=mode,table=LAW,law=OLD,policy=POLICY,model=MODEL,center=CENTER,records=records,
                groups=len(first_obs),stats=(infer(*metrics) if mode=='formal' else None))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(read(*map(Path,sys.argv[1:4]),sys.argv[4],sys.argv[5:]),indent=1,allow_nan=False))
