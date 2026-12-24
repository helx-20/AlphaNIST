"""Fit two pre-decision regressions using only the first cycle study's distinct train sources."""
import json
from pathlib import Path
import sys
import torch

from cycle_fit import PREFIX,CODE,read,path_for,compare
from cycle_report import check
from freeze_report import POLICY,NETS,LAW,RISK,sha
from fork_head import fit_xy,predict_xy,representation,merit,load_frozen

PIN='9c55b6ca729859b10dc0597165796f34fd5cbe1611cee9216b5f6c353f2103be'


def tf32_prob(net,x):
    """Approximate the training GPU's operand rounding. Accumulation order still differs."""
    from torch.nn.functional import linear
    def round10(z):
        return ((z.contiguous().view(torch.int32)+4096)&-8192).view(torch.float32)
    z=((x-net['mu'])/net['sd']).clamp(-10.,10.)
    for layer in (0,2,4):
        z=linear(round10(z),round10(net[f'layers.{layer}.weight']),net[f'layers.{layer}.bias'])
        if layer<4:
            z=z.relu()
    return z.softmax(1)[:,1:].sum(1).clamp(0.,1.)


def extract(net,record,data,r):
    n=len(data)
    x=record['x']
    v=record['val']
    assert x.shape==(n,294) and v.shape==(n,) and record['age']==r['at']
    obs=record['observed']
    rebuilt=torch.cat([obs['policy'],obs['perception'].reshape(n,768,3)[:,::16].flatten(1)],1)
    assert torch.equal(rebuilt,x)
    assert torch.equal(record['src'],data[:,0].long()) and torch.equal(record['dst'],data[:,1].long())
    assert torch.equal(record['estimate'],data[:,7])
    age=record['src'].new_full((n,),r['at'])
    features=representation(net,x,v,age)
    # CPU features are FP32. Separately compare the frozen GPU risk score in both precisions.
    gap=(features[:,258]-record['p'].double()).abs()
    approx=(tf32_prob(net,x)-record['p']).abs()
    assert gap.max()<.005 and approx.max()<.0015 and approx.mean()<2.e-5
    observed=dict(fp32=float(gap.max()),rounded=float(approx.max()),mean=float(approx.mean()))
    w=data[:,3]
    benefit=data[:,6]/w.square()
    t=data[:,4:6].mean(1)
    y=torch.stack([benefit,t],1)
    return features,y,w,observed


def collect(jobs,net,center,pilot):
    rows=[]
    proof=[]
    random=set()
    mat=center['material']
    ids=range(3200,3204) if pilot else range(3000,3064)
    for i in ids:
        root=path_for(jobs,'JudgePilot' if pilot else ('JudgeFirst' if i<3032 else 'JudgeSecond'))
        for j in range(2):
            r,h=read(root,i,j,'judge')
            assert r['calibration']==PIN and r['material']==mat[j] and r['random'] not in random
            random.add(r['random'])
            f=root/f'fit-{i}-{j}.pt'
            assert r['file']==sha(f)
            saved=torch.load(f,map_location='cpu',weights_only=True)
            _,a,_=check(r,pilot)
            data=torch.from_numpy(a)
            assert len(saved['x'])==len(data)
            proof.append(dict(i=i,j=j,sha=h,n=len(data),file=r['file'],rng=r['random']))
            if len(data):
                x,y,w,proof[-1]['precision']=extract(net,saved,data,r)
                rows.append((torch.full((len(data),),i),x,y,w))
    assert not random.intersection(t['random'] for t in center['raw'])
    return tuple(torch.cat(t) for t in zip(*rows,strict=True)),proof


def inspect(y,w,pred):
    n=len(w)
    assert pred.shape==y.shape==(n,2)
    val=merit(pred,w)
    bins=val.argsort(stable=True,descending=True).tensor_split(5)
    def summary(idx):
        a=y[idx]
        b=pred[idx]
        u=w[idx]
        return dict(n=len(idx),label=a.mean(0).tolist(),predicted=b.mean(0).tolist(),
                    negative=int((a[:,0]<0).sum()),rmse=(a-b).square().mean(0).sqrt().tolist(),
                    actual=float(a[:,0]@u.square()/a[:,1].sum()),
                    estimate=float(b[:,0]@u.square()/b[:,1].sum()))
    return dict(total=summary(torch.arange(n)),descending=[summary(b) for b in bins])


def build(jobs,risk,centers,pilot):
    assert sha(risk)==RISK and sha(centers)==PIN
    center=torch.load(centers,map_location='cpu',weights_only=True)
    net=torch.load(risk,map_location='cpu',weights_only=True)['model']
    assert (center['actor'],center['nets'],center['risk'],center['table'])==(POLICY,NETS,RISK,LAW)
    (block,x,y,w),proof=collect(jobs,net,center,pilot)
    assert torch.isfinite(y).all() and y[:,1].min()>=1 and y[:,1].max()<=318
    if pilot:
        assert set(block.tolist())==set(range(3200,3204))
        print('feature and suffix alignment passed',len(w),{k:max(r['precision'][k] for r in proof if r['n']) for k in ('fp32','rounded','mean')})
        return
    k=block<3048
    assert k.any() and (~k).any()
    partial=fit_xy(x[k],y[k])
    valid=inspect(y[~k],w[~k],predict_xy(partial,x[~k]))
    params=fit_xy(x,y)
    train=inspect(y,w,predict_xy(params,x))
    record=dict(version=1,model=net,params=params,blocks=list(range(3000,3064)),source=CODE,
                actor=POLICY,nets=NETS,law=LAW,risk=RISK,pin=PIN)
    report=dict(version=1,actor=POLICY,nets=NETS,law=LAW,risk=RISK,pin=PIN,source=CODE,
                rows=proof,train=int(k.sum()),valid=valid,refit=train)
    return record,report


if __name__=='__main__':
    torch.set_num_threads(2)
    jobs,risk,centers=map(Path,sys.argv[1:4])
    if sys.argv[4]=='pilot':
        build(jobs,risk,centers,True)
    else:
        target,file=map(Path,sys.argv[4:6])
        obj,summary=build(jobs,risk,centers,False)
        if not target.exists():
            with target.open('xb') as out:
                torch.save(obj,out)
        digest=sha(target)
        compare(obj,load_frozen(target,digest,'cpu'))
        summary['fit']=digest
        s=json.dumps(summary,indent=1,sort_keys=True,allow_nan=False)+'\n'
        if not file.exists():
            with file.open('x') as out:
                out.write(s)
        assert file.read_text()==s
        print('FORK_HEAD',digest,sha(file))
        print('N',summary['train'],summary['valid']['total']['n'],summary['refit']['total']['n'])
        print('valid',summary['valid']['total'])
        for b in summary['valid']['descending']:
            print(b['n'],b['actual'],b['estimate'])
