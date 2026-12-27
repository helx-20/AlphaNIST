"""Read authenticated reference rows only. No training and no policy selection."""
from pathlib import Path
import sys,time
import torch
import numpy as np
from hermite_io import load,save,touch,sha
from hermite_runtime import frozen,folder_for,chunk,records,FIRST,SECOND,THIRD,PILOT,POLICY,CODE
from gae_path import block
from gae_stats import LAM,inference,pack


def groups(mode):
    if mode=='pilot':
        return [range(PILOT,PILOT+1),range(PILOT+1,PILOT+2),range(PILOT+2,PILOT+4)]
    assert mode=='formal'
    return [range(FIRST,FIRST+48),range(FIRST+48,SECOND),range(SECOND,THIRD+96)]


def open_rows(file,name,inputs,code,pin,center):
    a=load(file)
    assert a['index']==name and a['policy']==POLICY and a['binding']==pin and a['code']==code
    assert a['center']==center and a['lam']==list(LAM) and len(a['cards'])==2
    for j,b in enumerate(a['cards']):
        rec=inputs[name,j]
        assert b['rank']==j and b['tape']==rec['rows']['reference']['sha']
        assert b['count']==rec['reference'] and b['steps']==rec['rows']['reference']['rows']
        assert b['mass']>0. and 0.<=b['gap']<.001
        assert np.isfinite(b['variance']).all()
    return a


def material(out,name,stamp):
    p=out/f'y-{name}.pt'
    data=load(p,stamp['vector'])
    assert data['index']==name and data['binding']==stamp['binding']
    y=data['sum']
    assert y.ndim==2 and len(y)==3 and y.dtype==torch.double and torch.isfinite(y).all()
    return y


def centers(out,mode,inputs,code,pin):
    vectors=[]
    packages=[]
    for g in groups(mode)[:2]:
        y=None
        mass=0.
        for name in g:
            path=out/f'block-{name}.json'
            r=open_rows(path,name,inputs,code,pin,None)
            v=material(out,name,r)
            y=v if y is None else y.add_(v)
            mass+=sum(b['mass'] for b in r['cards'])
            packages.append([name,sha(path)])
        assert mass>0.
        vectors.append(y/mass)
    target=dict(groups=packages,policy=POLICY,binding=pin,code=code,centers=torch.stack(vectors))
    return save(out/'means.pt',target)


def get_center(out,mode,code,pin):
    path=out/'means.pt'
    r=load(path)
    assert (r['policy'],r['binding'],r['code'])==(POLICY,pin,code)
    assert r['groups']==[[i,sha(out/f'block-{i}.json')] for seq in groups(mode)[:2] for i in seq]
    return sha(path),r['centers']


def sample(jobs,work,out,mode,tag,k,n,inputs,code,pin):
    assert 0<=k<n<=8 and torch.cuda.device_count()==1
    torch.set_float32_matmul_precision('high')
    dev='cuda:0'
    actor,_,source,scale=frozen(jobs,work,dev)
    if tag=='prepare':
        names=[i for g in groups(mode)[:2] for i in g]
        key=base=None
    else:
        assert tag=='test'
        names=list(groups(mode)[2])
        key,vec=get_center(out,mode,code,pin)
        base=vec.to(dev)
    dirs={i:folder_for(jobs,i)[0] for i in ([PILOT] if mode=='pilot' else [FIRST,SECOND,THIRD])}
    since=time.monotonic()
    for i in names[k::n]:
        path=out/f'block-{i}.json'
        if path.exists():
            stamp=open_rows(path,i,inputs,code,pin,key)
            assert sha(out/f'y-{i}.pt')==stamp['vector']
            continue
        cards=[]
        y=None
        folder=dirs[max(a for a in dirs if a<=i)]
        for rank in (0,1):
            rec=inputs[i,rank]
            tape,w,expected,_,_=chunk(folder,rec,'reference')
            d,s=block(actor,tape,w,expected,source,scale,base)
            d.update(rank=rank,tape=rec['rows']['reference']['sha'])
            cards.append(d)
            y=s if y is None else y.add_(s)
            del tape,s
        assert y.shape==(len(LAM),scale.numel())
        digest=save(out/f'y-{i}.pt',dict(index=i,sum=y,binding=pin))
        result=dict(binding=pin,index=i,code=code,policy=POLICY,lam=LAM,vector=digest,cards=cards,center=key)
        save(path,result)
        print(tag.upper(),i,round(time.monotonic()-since,2),torch.cuda.max_memory_allocated()//2**20,flush=True)


def products(y,scale,stride=32768):
    assert y.ndim==3 and y.shape[0]==3 and scale.shape==(y.shape[-1],)
    assert y.dtype==scale.dtype==torch.double
    z=y.flatten(0,1)
    n=y.shape[1]
    g=torch.zeros(2,3*n,3*n,dtype=z.dtype,device=z.device)
    for i in range(0,len(scale),stride):
        s=slice(i,i+stride)
        u=z[:,s].contiguous()
        v=u*scale[s]
        g[0].addmm_(u,u.T)
        g[1].addmm_(v,v.T)
    return pack(g.cpu().numpy().reshape(2,3,n,3,n))


def report(jobs,work,out,mode,inputs,code,pin):
    key,cv=get_center(out,mode,code,pin)
    _,_,_,scale=frozen(jobs,work,'cpu')
    assert cv.shape==(2,3,len(scale))
    t=groups(mode)
    assert len(list(out.glob('block-*.json')))==len(inputs)//2
    ref=load(work/('fv94'+mode+'.json'),pin)
    y=torch.empty(3,len(t[2]),len(scale),dtype=torch.double)
    all_blocks=[]
    totals=[]
    for g in t:
        for index,i in enumerate(g):
            use=g==t[2]
            r=open_rows(out/f'block-{i}.json',i,inputs,code,pin,key if use else None)
            cards=r['cards']
            x=np.sum([[b['count'],b['steps'],*b['raw']] for b in cards],0)
            np.testing.assert_allclose(x,ref['measure'][len(all_blocks)][:4],rtol=1.e-11,atol=1.e-8)
            all_blocks.append(r)
            if use:
                y[:,index]=material(out,i,r)
                totals.append(np.r_[x[:2],np.sum([b['variance'] for b in cards],axis=0).ravel()])
    data=np.stack(totals)
    assert data.shape==(len(t[2]),8)
    cross=products(y,scale)
    pilot=mode=='pilot'
    stats=None if pilot else inference(data,cross)
    result=dict(version=CODE,code=code,policy=POLICY,mode=mode,reference=pin,center=key,
                lam=LAM,scheduled=[[g.start,g.stop] for g in t],
                max_gap=max(b['gap'] for s in all_blocks for b in s['cards']),
                blocks=all_blocks,rows=data.tolist(),pairs=None if pilot else cross.tolist(),stats=stats)
    target=work/('gae95'+mode+'.json')
    print('REPORT',save(target,result),len(all_blocks),result['max_gap'],flush=True)
    if stats:
        for m,d in stats['interpretation'].items():
            print('MATCH',m,d)
            for name,row in stats['scales'][m].items():
                print(m,name,*[round(row[k],7) for k in ('value','lower','upper')])


def main(jobs,work,out,mode,op,k,n):
    assert mode in ('pilot','formal') and out.is_dir() and out.name.startswith('gae95'+mode)
    assert 0<=k<n<=8
    torch.set_num_threads(4 if op=='report' else 2)
    pin,inputs=records(work,mode)
    code=touch(out)
    if op in ('test','prepare'):
        sample(jobs,work,out,mode,op,k,n,inputs,code,pin)
    else:
        assert (k,n)==(0,1)
        if op=='calibrate':
            print('CENTERS',centers(out,mode,inputs,code,pin))
        else:
            assert op=='report'
            report(jobs,work,out,mode,inputs,code,pin)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:4]),*sys.argv[4:6],*map(int,sys.argv[6:8]))
