"""Cross-fitted state/innovation regressions for a fixed training policy. CUDA only at CLI."""
from pathlib import Path
import math
import os,sys,json,time
import torch
from torch.nn.utils import clip_grad_norm_
from sensitivity_cache import (prepare,inspected,scaler,source_stamp,FITTING,PATH,persist)
from sensitivity_read import PLAN,ACT,NET,SOURCE,digest,receipt,load
from sensitivity_model import (Head,DIM,SCALE,GAPS,MODELS,objective,pairs,network,offsets,
                               targets,predict,distributions,check_starts,batch_index,checking)

BATCH=16384
HYPER={'state':(6,0.002),'coefficient':(4,0.0015)}
STAGES=(*FITTING,*(f'{g}{v}' for g,v in MODELS))
SET='Sensitivity88v1'


def version():
    return dict(**source_stamp(),fit=digest(Path(__file__)),plan=PLAN,actor=ACT,nets=NET,source=SOURCE)


def fitdata(w):
    ix={};stamps={}
    for name in FITTING:
        ix[name],stamps[name]=batch_index(w,name)
    checking(ix,stamps)
    _,stamp=scaler(w,index=ix)
    return ix,stamps,stamp


def setup(dev,seed):
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    torch.cuda.set_device(dev)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.use_deterministic_algorithms(True)


def trainer(width,dev,seed,sizes,mode='state',batch=BATCH,hyper=None):
    """Generator accepts chunks. No episode filtering or post-outcome weights."""
    assert mode in HYPER and (width==1)==(mode=='state')
    epochs,lr=HYPER[mode] if hyper is None else hyper
    assert seed>0 and len(sizes)>0 and min(sizes)>0 and epochs>=1
    rand=torch.Generator(device=dev).manual_seed(seed+1)
    head=Head(width).to(dev)
    optim=torch.optim.AdamW(head.parameters(),lr=lr,weight_decay=.01,fused=dev.type=='cuda')
    ij=pairs(dev)
    step=0
    steps=epochs*sum(math.ceil(n/batch) for n in sizes)
    history=[]
    for it in range(epochs):
        total=torch.zeros((),dtype=torch.double,device=dev)
        n=0
        for j in range(len(sizes)):
            block=yield (it,j)
            x,p,y=block
            assert len(x)==len(p)==len(y)==sizes[j]
            indices=torch.randperm(len(x),device=dev,generator=rand)
            for take in indices.split(batch):
                u=step/max(1,steps-1)
                optim.param_groups[0]['lr']=lr*min(1.,(1+step)/max(1.,.025*steps))*(.06+.94*.5*(1.+math.cos(math.pi*u)))
                optim.zero_grad(set_to_none=True)
                loss=objective(head,x.index_select(0,take),p.index_select(0,take),y.index_select(0,take),ij)
                loss.backward()
                clip_grad_norm_(head.parameters(),1.)
                optim.step()
                total.add_(loss.detach().double(),alpha=len(take))
                n+=len(take)
                step+=1
            del x,p,y,indices,take,block,loss
        value=float(total/n)
        assert n==sum(sizes) and math.isfinite(value)
        history.append(value)
        print('EPOCH',it+1,n,value,flush=True)
    assert step==steps
    weights={k:v.cpu().clone() for k,v in head.state_dict().items()}
    assert all(a.isfinite().all() for a in weights.values())
    yield (weights,history,step)


def learn(width,dev,seed,sizes,make,mode='state',**opts):
    train=trainer(width,dev,seed,sizes,mode,**opts)
    ticket=next(train)
    while len(ticket)==2:
        ticket=train.send(make(*ticket))
    return ticket


def signature(w,name):
    assert name in STAGES
    return w/f'{SET}{name.capitalize()}.pt'


def read_weights(w,name,stamps,stamp):
    file=signature(w,name)
    meta=json.loads(file.with_suffix('.json').read_bytes())
    assert meta['version']==version() and meta['indices']==stamps and meta['scaler']==stamp
    assert meta['stage']==name and meta['seed']==881000+100*STAGES.index(name)
    state=load(file,meta['model'])
    return state,meta


def deposit(w,name,stamps,stamp,result,extra):
    weights,history,steps=result
    f=signature(w,name)
    if f.exists():
        other=torch.load(f,map_location='cpu',weights_only=True)
        assert weights.keys()==other.keys() and all(torch.equal(other[k],v) for k,v in weights.items())
    else:
        with f.open('xb') as h:
            torch.save(weights,h)
    mode='state' if name in FITTING else 'coefficient'
    record=dict(stage=name,version=version(),seed=881000+100*STAGES.index(name),
                scaler=stamp,indices=stamps,model=digest(f),curve=history,steps=steps,
                schedule=list(HYPER[mode]),batch=BATCH,**extra)
    mark=receipt(f.with_suffix('.json'),record)
    assert read_weights(w,name,stamps,stamp)[1]==record
    print('FITTED',name,mark,record['model'],flush=True)


def fit_m(w,name,ix,stamps,stamp,cdf,dev):
    assert name in FITTING
    n=ix[name]['rows']
    x=torch.empty(n,DIM,dtype=torch.float16,device=dev)
    p=torch.empty(n,device=dev)
    y=torch.empty_like(p)
    start=0
    hashes=[]
    for j,rec in enumerate(ix[name]['records']):
        z,sha=inspected(name,j,ix,stamp)
        check_starts(cdf,rec['seed'],z['slot'])
        s=slice(start,start+rec['rows'])
        for out,k in ((x,'x'),(p,'p'),(y,'failed')):
            out[s].copy_(z[k])
        hashes.append(sha)
        start=s.stop
        if (j+1)%32==0:
            print('M_INPUT',j+1,start,flush=True)
        del z
    assert start==n and len(set(hashes))==128
    result=learn(1,dev,881000+100*STAGES.index(name),[n],lambda i,j:(x,p,y))
    deposit(w,name,stamps,stamp,result,dict(rows=n,starts=ix[name]['n'],cache=hashes))


def residual_file(part,pos):
    assert part in FITTING and 0<=pos<128
    return PATH/f'target-{part}-{pos:03d}.pt'


def generate(w,part,ix,stamps,stamp,cdf,dev):
    assert part in FITTING
    other=FITTING[1-FITTING.index(part)]
    state,model=read_weights(w,other,stamps,stamp)
    train_meta=read_weights(w,part,stamps,stamp)[1]
    net=network(state,1,dev)
    inputs=[]
    n=0
    square=torch.zeros(3,dtype=torch.float64,device=dev)
    for pos,rec in enumerate(ix[part]['records']):
        z,sha=inspected(part,pos,ix,stamp)
        assert train_meta['cache'][pos]==sha
        check_starts(cdf,rec['seed'],z['slot'])
        p=predict(net,z['x'].to(dev),z['p'].to(dev))
        left=offsets(z['steps'].to(dev),len(p))[3]
        goal=targets(p,z['failed'].to(dev),left)
        assert goal.isfinite().all() and goal.abs().max()<=1.
        n+=len(goal)
        square+=goal.double().square().sum(0)
        f=residual_file(part,pos)
        if f.exists():
            assert torch.equal(torch.load(f,map_location='cpu',weights_only=True),goal.cpu())
            state_sha=digest(f)
        else:
            state_sha=persist(f,goal.cpu())
        inputs.append(dict(target=state_sha,feature=sha))
        if (pos+1)%32==0:
            print('LABELS',part,pos+1,n,flush=True)
    assert n==ix[part]['rows'] and len(inputs)==128
    out=dict(part=part,teacher=other,model=model['model'],source=version(),scaler=stamp,
             indices=stamps,inputs=inputs,rows=n,squared=(square/n).tolist())
    mark=receipt(w/f'{SET}Labels{part.capitalize()}.json',out)
    print('CROSS_FITTED',part,other,n,out['squared'],mark,flush=True)


def partition(ix,blocks=4):
    # Both fitting halves present in every contiguous block.
    assert 128%blocks==0
    groups=[[(part,pos) for pos in range(j,128,blocks) for part in FITTING] for j in range(blocks)]
    assert len(set(sum(groups,[])))==256
    return groups,[sum(ix[a]['records'][p]['rows'] for a,p in b) for b in groups]


def fit_b(w,name,ix,stamps,stamp,dev):
    gap,width=MODELS[STAGES.index(name)-len(FITTING)]
    assert name==f'{gap}{width}'
    col=GAPS.index(gap)
    cross={};seen={}
    for part in FITTING:
        f=w/f'{SET}Labels{part.capitalize()}.json'
        info=json.loads(f.read_bytes())
        assert info['source']==version() and info['indices']==stamps and info['scaler']==stamp
        other=FITTING[1-FITTING.index(part)]
        assert info['part']==part and info['teacher']==other and info['rows']==ix[part]['rows']
        assert info['model']==read_weights(w,other,stamps,stamp)[1]['model']
        seen[part]=digest(f)
        cross[part]=info['inputs']
    groups,sizes=partition(ix)
    def make(it,j):
        x=torch.empty(sizes[j],DIM,dtype=torch.float16,device=dev)
        p=torch.empty(len(x),device=dev)
        y=torch.empty((len(x),9),device=dev)
        start=0
        for part,pos in groups[j]:
            cache=cross[part][pos]
            z,sha=inspected(part,pos,ix,stamp,rehash=(it==0))
            file=residual_file(part,pos)
            assert cache['feature']==sha
            if it==0:
                assert digest(file)==cache['target']
            goal=torch.load(file,map_location='cpu',weights_only=True,mmap=True)
            assert goal.shape==(len(z['x']),3)
            sel=slice(start,start+len(goal))
            x[sel].copy_(z['x'])
            p[sel].copy_(z['p'])
            y[sel,:8].copy_(z['eps'])
            y[sel,8].copy_(goal[:,col])
            start=sel.stop
        assert start==len(p)
        print('B_INPUT',name,it,j,start,flush=True)
        return x,p,y
    result=learn(width,dev,881000+100*STAGES.index(name),sizes,make,'coefficient')
    deposit(w,name,stamps,stamp,result,dict(rows=sum(sizes),starts=sum(rec['n'] for rec in ix.values()),
                                            cross=seen,target=gap,width=width,scale=SCALE))


def run(w,name,root,risk_path,dev):
    prepare()
    ix,stamps,stamp=fitdata(w)
    setup(dev,881000+100*(STAGES.index(name) if name in STAGES else 91))
    print('BEGIN',name,torch.__version__,torch.cuda.get_device_name(dev),flush=True)
    if name in FITTING:
        fit_m(w,name,ix,stamps,stamp,distributions(root,risk_path,dev),dev)
    elif name in ('label_first','label_second'):
        generate(w,name[6:],ix,stamps,stamp,distributions(root,risk_path,dev),dev)
    else:
        assert name in STAGES
        fit_b(w,name,ix,stamps,stamp,dev)
    print('DONE',name,torch.cuda.max_memory_allocated(dev),flush=True)


if __name__=='__main__':
    assert len(sys.argv)==4
    run(Path.cwd(),sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]),torch.device('cuda:0'))
