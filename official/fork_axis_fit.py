"""Two conditional mean regressions with an identical feature map and one duration predictor."""
import json
import torch
from fork_head import fit_xy,predict_xy
from refit_panels import iterate,sha,fields
from refit_fit import receipt,signature,tensor_sha
from refit_head import PRICE,CUTOFF

HOLD='af1cb8d498a5b4f7562801c7bb58dab18729fc837115b9a8af36cae0996a7edc'
LOG='9852b2ecff90822a35be6d39a301ccb048e37428e737751d20db8915b348af5b'
RULES=('legacy','raw','scaled')
SCALES=('raw_suffix','raw_full','scaled_suffix','scaled_full')


def response(r,k):
    x=torch.tensor(r['forks'],dtype=torch.double)
    ref=r['reference']
    assert ref['count']==128 and 128<=ref['length']<=128*350
    if k==0:
        assert r['at']%32==0 and r['linear']['policy']==r['actor']
        a=r['linear']
        y=torch.tensor(a['gains'],dtype=torch.double)
        parts=torch.stack((x[:,6],x[:,6],y,y),1)
    else:
        assert k==1
        def get(name):
            a=r['credit'][name]
            assert tuple(a['columns'])==('full','suffix','prefix','cross')
            f=torch.tensor(a['values'],dtype=torch.double)
            assert f.shape==(len(x),4)
            assert ((f[:,0]-f[:,1:].sum(1)).abs()<=1.01e-10*(1+f.abs().sum(1))).all()
            assert r['at']<32 or not f[:,2:].any()
            return f[:,[1,0]]
        a=r['credit']['adam']
        parts=torch.cat([get('raw'),get('adam')],1)
    torch.testing.assert_close(parts[:,1],x[:,6],atol=1.e-8,rtol=1.e-10)
    base=torch.tensor([ref['length'],ref['variance'],a['reference']],dtype=torch.double)
    assert parts.shape==(len(x),4) and torch.isfinite(parts).all()
    assert (base>0).all() and torch.isfinite(base).all()
    return parts,base


def collect(jobs,old,docs):
    inputs=[]
    for k,i,rank,r,f,(y,w,*_) in iterate(jobs,docs):
        v,base=response(r,k)
        n=len(w)
        age=torch.full((n,),r['at'])
        u=fields(old['model'],f['x'],f['val'],age)
        assert n and (v[:,0]/w.square()==y[:,0]).all()
        adj=torch.stack((v[:,2]/w.square(),y[:,1]),1)
        inputs.append((u,y,adj,torch.full((n,),i>=CUTOFF[k]),torch.full((n,),k),age,
                       base[None],torch.tensor([i>=CUTOFF[k]])))
    return tuple(torch.cat(x) for x in zip(*inputs,strict=True))


def fit(data,root,final):
    x,y,a,hold,src,age,reference,ref_hold=data
    assert hold.dtype==ref_hold.dtype==torch.bool
    assert len(reference)==1536 and int(ref_hold.sum())==384 and len(x)==156754
    assert sha(root/'refitHold76.json')==HOLD and sha(root/'refitLog76.json')==LOG
    info=json.loads((root/'refitHold76.json').read_bytes())
    log=json.loads((root/'refitLog76.json').read_bytes())
    raw=receipt(x,y,hold,src,age)
    assert raw==info['data']==log['data']
    mask=torch.ones_like(hold) if final else ~hold
    refs=reference if final else reference[~ref_hold]
    totals=refs.sum(0)
    rates=totals[1:]/totals[0]
    assert (rates>0).all()
    first=fit_xy(x[mask],y[mask])
    assert signature(first)==(log['params'] if final else info['partial'])
    second=fit_xy(x[mask],a[mask])
    assert all(torch.equal(first[k],second[k]) for k in ('mu','sd'))
    assert torch.equal(first['coef'][:,1],second['coef'][:,1])
    assert torch.equal(first['scale'][1],second['scale'][1])
    meta=dict(prices=rates.tolist(),historical=PRICE,totals=totals.tolist(),ref_cards=len(refs),
              ref_sha=tensor_sha(refs),stage='final' if final else 'held_out',raw=signature(first),
              scaled=signature(second),source=raw['input'],linear=tensor_sha(a,hold),
              n=int(mask.sum()),validation=int(hold.sum()),scaled_neg=int((a[mask,0]<0).sum()),
              raw_neg=int((y[mask,0]<0).sum()))
    return first,second,meta


def scores(first,second,u,w,rates):
    x=predict_xy(first,u)
    y=predict_xy(second,u)
    assert torch.equal(x[:,1],y[:,1]) and (w>0).all() and w.shape==(len(u),)
    a=x[:,0]*w.square()
    b=y[:,0]*w.square()
    z=torch.stack((a/PRICE,a/rates[0],b/rates[1]),1)-x[:,1:2]
    assert torch.isfinite(z).all()
    return z
