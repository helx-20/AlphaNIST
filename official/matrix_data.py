"""Sufficient statistics for finite Gaussian shifts, from the original single-path records."""
from pathlib import Path
import os,sys,json
import numpy as np
import torch
from sensitivity_read import WIDTH,digest,read_index,verified,law,PARTS,receipt,ACT
from sensitivity_model import offsets
from sense_actor import BUNDLE,head,coefficients

PLAN='4b12f35da69cb16ea9b99108d2499e5233531effa82c641e27c998702b27c5c7'
INDEX={'select':'0135a788f1f5928b0cbe86f572591b2e9dc3662660c956589831011c4f8731e5',
       'hold':'b0f7f89c26beaed37c393bfdd3acb0a2084756e539dc9268cc213d2e221f38ec',
       'check':'84e6a6bc9552b09c76cb20ec2c01661502ef175ba3687796a106dcc27085a1fd'}
BASE=Path(__file__).resolve().parent


def vectors(linear,length):
    """Causal cap for a complete, contiguous first episode in each lane."""
    assert linear.shape==(int(length.sum()),8) and length.ndim==1
    assert 1<=length.min()<=length.max()<=350 and not linear.is_cuda
    begin,lane,age,_=offsets(length,len(linear))
    raw=linear.double()*64.
    sq=raw.square().sum(1)
    grid=sq.new_zeros((len(length),351))
    grid[lane,age+1]=sq.clamp_max(1./64.)
    history=grid.cumsum(1)[lane,age]
    cost=torch.minimum(sq,(.25-history).clamp(0.,1./64.))
    v=raw*torch.sqrt(cost/sq.clamp_min(1.e-100))[:,None]
    assert torch.isfinite(v).all() and v.square().sum(1).max()<=1./64.+1.e-14
    return v,lane


def sufficient(v,eps,lane,n):
    assert eps.shape==v.shape==(len(lane),8) and v.dtype==eps.dtype==torch.double
    def aggregate(a):
        out=v.new_zeros((n,8,8))
        for j in range(0,len(lane),32768):
            sl=slice(j,j+32768)
            out.index_add_(0,lane[sl],a[sl,:,None]*v[sl,None,:])
        return out
    x=aggregate(eps)
    s=aggregate(v)
    assert torch.equal(s,s.transpose(1,2)) and torch.isfinite(x).all()
    assert s.diagonal(dim1=1,dim2=2).sum(1).max()<=.25+1.e-12
    return x,s


def directory(part):
    assert part in INDEX
    return Path(f'Matrix92{part.capitalize()}v1')


def check_sources(part):
    name=Path(f'sensitivityIndex88{part.capitalize()}.json')
    assert digest(name)==INDEX[part] and digest(Path('Sensitivity88v1Sealed.pt'))==BUNDLE
    return read_index(name,part)


def tensors(base,part,r,inputs,model):
    item=verified(base,part,r['i'],r['rank'],r['raw'])
    initial,weight=inputs
    task,slot=item['task'].long(),item['slot'].long()
    y=item['label'].long()
    assert (0<=slot).all() and (slot<len(initial)).all()
    assert torch.equal(initial[slot].long(),task) and torch.equal(weight[slot].float(),item['weight'])
    assert r['seed']==7700000+20*r['i']+r['rank']
    d=item['data']
    n=len(y)
    assert n==WIDTH and (y>=0).all() and (y<=2).all() and d.shape==(r['rows'],169)
    assert torch.isfinite(d).all() and torch.isfinite(weight).all()
    length=item['steps'].long()
    start,lane,age,left=offsets(length,len(d))
    assert (left>0).all() and length.sum()==len(d)
    pieces=[]
    for j in range(0,len(d),32768):
        sl=slice(j,j+32768)
        a=d[sl]
        b=coefficients(model,a[:,:150],a[:,150:158],a[:,158],a[:,159:161],age[sl],task[lane[sl]])
        pieces.append(b[:,:8].clone())
    v,ids=vectors(torch.cat(pieces),length)
    assert torch.equal(ids,lane)
    x,s=sufficient(v,d[:,161:].double(),lane,n)
    return dict(x=x.numpy(),s=s.numpy(),task=task.numpy(),y=y.numpy(),w=weight[slot].numpy())


def read_data(src):
    with np.load(src,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


@torch.inference_mode()
def run(root,base,lawfile,part):
    assert part in INDEX
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(912)
    torch.use_deterministic_algorithms(True)
    info=check_sources(part)
    out=directory(part)
    out.mkdir(mode=0o700,exist_ok=True)
    model=head(Path('Sensitivity88v1Sealed.pt'),'cpu')
    t,_,q=law(root,lawfile)
    weight=(.2/torch.bincount(t)[t].double())/q
    assert weight.min()>0. and abs(float((weight*q).sum())-1.)<1.e-11
    code=digest(Path(__file__))
    rows=[]
    for j,r in enumerate(info['records']):
        dst=out/f"m-{r['i']}-{r['rank']}.npz"
        stamp=dst.with_suffix('.json')
        proof=dict(part=part,code=code,source=r['raw'],actor=ACT,plan=PLAN,head=BUNDLE,rank=r['rank'],i=r['i'])
        if stamp.exists():
            row=json.loads(stamp.read_bytes())
            assert all(row[k]==v for k,v in proof.items()) and digest(dst)==row['record']
        else:
            z=tensors(base,part,r,(t,weight),model)
            if dst.is_file():
                old=read_data(dst)
                assert set(old)==set(z) and all(np.array_equal(v,old[k]) for k,v in z.items())
            else:
                tmp=dst.with_suffix(f'.{os.getpid()}.tmp')
                with tmp.open('xb') as f:
                    np.savez(f,**z)
                os.link(tmp,dst)
                tmp.unlink()
            row=dict(**proof,record=digest(dst),n=len(z['y']),failed=int((z['y']>0).sum()))
            receipt(stamp,row)
        rows.append(row)
        if (j+1)%16==0:
            print('MATRIX_CARDS',part,j+1,flush=True)
    assert sum(r['n'] for r in rows)==524288
    stats=dict(part=part,code=code,index=INDEX[part],operator=BUNDLE,plan=PLAN,records=rows)
    print('MATRIX_COMPLETE',part,receipt(out/'summary.json',stats),flush=True)


def groups(part):
    out=directory(part)
    original=check_sources(part)
    stats=json.loads((out/'summary.json').read_bytes())
    code=digest(Path(__file__))
    assert stats['index']==INDEX[part] and stats['operator']==BUNDLE and stats['part']==part
    assert stats['code']==code and stats['plan']==PLAN
    for r,row in zip(original['records'],stats['records'],strict=True):
        f=out/f"m-{r['i']}-{r['rank']}.npz"
        assert r['raw']==row['source'] and r['rank']==row['rank'] and r['i']==row['i']
        assert row['actor']==ACT and row['code']==code and row['plan']==PLAN and row['head']==BUNDLE
        assert digest(f)==row['record'] and json.loads(f.with_suffix('.json').read_bytes())==row
        z=read_data(f)
        assert set(z)=={'s','x','w','task','y'}
        assert z['s'].shape==z['x'].shape==(WIDTH,8,8)
        assert all(len(x)==WIDTH and np.isfinite(x).all() for x in z.values())
        assert (z['w']>0).all() and np.isin(z['task'],np.arange(5)).all() and np.isin(z['y'],[0,1,2]).all()
        assert row['n']==WIDTH and row['failed']==(z['y']>0).sum()
        yield r,z


if __name__=='__main__':
    assert len(sys.argv)==5
    os.umask(0o077)
    run(*(Path(v) for v in sys.argv[1:4]),sys.argv[4])
