"""Check first-pass and all twenty exposures separately. Each row has at least one ticket."""
from pathlib import Path
import argparse
import json
import torch
from clean_review import audit,load,sha,fields,N,T


def check(tab,cov,moments,u):
    assert tab['tick']==T*u and tab['counts'].shape==(u,38)
    z=tab['counts']
    assert z.dtype==torch.float64 and torch.isfinite(z).all()
    all_rows,failed=z[:,:17],z[:,17:34]
    assert (failed>=0).all() and (all_rows>=failed).all()
    assert torch.equal(z[:,:34],z[:,:34].long())
    x=torch.arange(1,18,dtype=z.dtype)
    assert (all_rows.sum(1)==N).all() and ((all_rows*x).sum(1)==5*N).all()
    assert (z[:,34]>=0).all() and (z[:,34]<=2.e-7).all()
    assert torch.equal(z[:,35:],torch.stack(list(moments['summary'].values()))[:,:3])
    assert moments['tick']==T*u and cov['ticks']==T*u
    h=cov['rows']
    i=h[:,0].long()//N
    n=5.*h[:,4]/h[:,5]
    assert torch.isfinite(n).all() and (n-n.round()).abs().le(1.e-8).all()
    j=n.round().long()
    assert ((j>=1)&(j<=17)).all()
    tally=torch.bincount(i*17+j-1,minlength=u*17).reshape(u,17)
    assert torch.equal(tally,failed)
    assert ((h[:,6]*5-j).abs()<=4).all()
    delta=(h[:,5].float().double()*j/5.-h[:,4]).abs()
    assert (delta<=z[i,34]+1.e-14).all()
    return dict(all_rows=all_rows.sum(0).long().tolist(),failures=tally.sum(0).tolist(),
        failure_draws=int((failed*x).sum()),failure_weight=float(h[:,4].sum()),
        reconstructed_weight=float((h[:,5].float().double()*j/5.).sum()),
        max_rounding_error=float(z[:,34].max()))


def whole(home,shared,tag,version,score,risk):
    r=audit(home,shared,tag,version,score,risk)
    u=r['updates']
    log=(home/'work/NIST-official'/(tag+'.log')).read_text()
    assert len(fields(log,'CLEAN_TWENTY'))==2*(1+u//50)
    r['conditional']['full_error_est_scope']='first four minibatches only'
    r['twenty']={}
    folder=home/'training/target20/search'/tag
    for seed in (80,81):
        def get(label):
            path=folder/f'{label}-{seed}.pt'
            stamp=sha(path)
            assert stamp==r['files'].setdefault(path.name,stamp)
            return load(path)
        m=check(get('twenty'),get('coverage-control'),get('four'),u)
        assert sum(m['failures'])==r['seeds'][str(seed)]['counts'][2]
        r['twenty'][str(seed)]=m
    return r


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('home',type=Path)
    p.add_argument('shared',type=Path)
    p.add_argument('tag')
    p.add_argument('version')
    p.add_argument('--score',type=Path)
    p.add_argument('--risk',default='-')
    torch.set_num_threads(2)
    print(json.dumps(whole(**vars(p.parse_args())),allow_nan=False,sort_keys=True))
