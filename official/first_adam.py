"""Re-run the very first classifier update with a fixed input gradient, including Adam's denominator."""
import json
from pathlib import Path
import sys
import torch
import flow_fit
from more_plan import REFERENCE
from grow_source import parent_risk
from search_trial import Trial
from flow_paths import schedule
from flow_proof import samples
from refresh_trace import checksum
from state_risk import load,digest


def grab(root):
    assert digest(Path(flow_fit.__file__))=='367fbac2853316486fccba259ab07b0d1cbac3ba238f82baec15de9fc46c7f9b'
    tr=Trial('growtree',74,4000)
    f=tr.folder(root/'target20')
    c=schedule(tr.updates)[0]
    assert c.at==64000
    origin=parent_risk(root,tr.name,REFERENCE)
    state=origin['model']
    assert len(state)==8
    path=next(k for k in state if k.endswith('0.weight'))
    original=state[path]
    assert original.shape==(256,294)
    first=[]
    class Stop(Exception):
        pass
    step=torch.optim.Adam.step
    def measured(opt):
        p=opt.param_groups[0]['params'][0]
        assert torch.equal(p,original)
        first.append(p.grad.clone())
        raise Stop()
    try:
        torch.optim.Adam.step=measured
        flow_fit.train(state,samples(f,c.at),c)
    except Stop:
        pass
    finally:
        torch.optim.Adam.step=step
    assert len(first)==1
    return original,first[0]


def changes(x,y):
    assert x.dtype==y.dtype==torch.float32
    d=x!=y
    bits=(x.view(torch.int32).long()-y.view(torch.int32).long()).abs()
    return dict(count=int(d.sum()),peak=float((x-y).abs().max()),bits=int(bits.max()),
                first=torch.where(d.flatten())[0][:8].tolist())


@torch.no_grad()
def trial(x,grad,n,reference):
    def adam():
        p=torch.nn.Parameter(x.clone())
        opt=torch.optim.Adam([p],lr=flow_fit.LR)
        p.grad=grad.clone()
        opt.step()
        m=opt.state[p]
        avg,sq=m['exp_avg'],m['exp_avg_sq']
        assert tuple(opt.param_groups[0]['betas'])==(.9,.999) and opt.param_groups[0]['eps']==1.e-8
        return p.detach(),avg,sq
    p,a,b=adam()
    u=b.sqrt()
    v=u/((1.-.999)**.5)
    d=v+1.e-8
    ref=reference
    if not ref:
        ref.update(grad=grad,avg=a,sq=b,sqrt=u,div=v,eps=d,update=p,manual=p)
    assert torch.equal(ref['grad'],grad)
    groups={}
    def check(key,y):
        den=groups.setdefault(key,{})
        if torch.equal(y,ref[key]):
            h='equal'
        else:
            h=checksum(y)
            if h not in den:
                den[h]=dict(n=0,**changes(ref[key],y))
        den.setdefault(h,dict(n=0))['n']+=1
    for _ in range(n):
        y,m,q=adam()
        check('avg',m)
        check('sq',q)
        check('update',y)
        # Use each operation in isolation on fixed inputs throughout this loop.
        check('sqrt',ref['sq'].sqrt())
        check('div',ref['sqrt']/((1.-.999)**.5))
        check('eps',ref['div'].clone().add_(1.e-8))
        check('manual',x.clone().addcdiv_(ref['avg'],ref['eps'],value=-flow_fit.LR/(1.-.9)))
    return groups


if __name__=='__main__':
    torch.set_num_threads(4)
    x,grad=grab(Path(sys.argv[1]))
    ref={}
    out={}
    for num in (4,1,2,4):
        torch.set_num_threads(num)
        out[str(len(out))+'-'+str(num)]=trial(x,grad,512,ref)
    print(json.dumps(dict(original=checksum(x),grad=checksum(grad),base={k:checksum(v) for k,v in ref.items()},
                          version=str(torch.__version__),cpu=torch.backends.cpu.get_cpu_capability(),probes=out)))
