"""Fixed slots in the held-out training split. Diagnose failure estimation, not PPO."""
from pathlib import Path
import json,sys
import torch
from clean_fit import read,load,split,Risk,digest,signature,stats
from clean_law import law,ratio,CERT


def table(t,fail,length,models):
    """Evaluate a single-weight (not self-normalized) failure mean and its time scaling."""
    assert t.ndim==1 and t.dtype==torch.long
    assert fail.shape==t.shape==length.shape and length.min()>=1 and length.max()<=350
    assert 0.<=fail.min()<=fail.max()<=1.
    drop=torch.zeros_like(t,dtype=torch.bool)
    p,_,_=law(t,torch.ones_like(t,dtype=torch.float64),drop,'base')
    mu=float(p@fail)
    ref=mu*(1.-mu)
    unit=float(p@length)
    assert ref>0
    def assess(q):
        w=ratio(p,q)
        assert torch.allclose(w*q,p,rtol=1.e-12,atol=1.e-16)
        actual=float(q@fail)
        variance=float((q*w.square())@fail)-mu**2
        cost=float(q@length)
        assert abs(float(q@(w*fail))-mu)<1.e-12 and variance>0
        return dict(draw_failure=actual,weighted_failure=float(q@(w*fail)),cost=cost,
                    variance=variance,step_product=variance*cost,save_per_start=1.-variance/ref,
                    save_per_step=1.-variance*cost/(ref*unit),ess_ratio=float(1./(q@w.square())),
                    mass_by_task=torch.bincount(t,weights=q,minlength=5).tolist())
    out=dict(uniform=assess(p))
    for k,s in models.items():
        for method in ['risk','root']:
            _,q,_=law(t,s,drop,method)
            out[k+'_'+method]=assess(q)
    return out


@torch.inference_mode()
def report(old,screen,folder):
    torch.set_num_threads(4)
    z=json.loads((folder/'cleanFit131.json').read_bytes())
    assert digest(folder/'selected.pt')==z['selected'] and digest(folder/'scores.pt')==z['table']
    old_path=old/'target20/search/SearchGrowplainS78U4000/risk-128000.pt'
    assert digest(old_path)==z['summary']['old_sha']
    candidate=load(folder/'selected.pt')
    assert candidate['summary']==z['summary']
    x,m,info=read([screen/f'gather{i}-a.pt' for i in (6,7)])
    assert info==candidate['summary']['sources'] and all(u['screen']==CERT for u in info)
    held=split(m)['held']
    mark=m[held]
    summary=stats(mark)
    assert summary==z['summary']['splits']['held']
    ids=mark[:,0].long().argsort().view(-1,4)
    slot=mark[ids[:,0],0].long()
    t=mark[ids[:,0],5].long()
    fail=(mark[ids,3]!=0).double().mean(1)
    length=mark[ids,1].double().mean(1)
    predictions={}
    net=Risk().eval()
    for key,weights in [('previous',load(old_path)['model']),('current',candidate['model'])]:
        assert signature(weights)==z['summary'][key]
        net.load_state_dict(weights,strict=True)
        v=torch.cat([net(x[b,0]).double().softmax(1)[:,1:].sum(1) for b in held.split(8192)])
        predictions[key]=v[ids].mean(1)
    selected=load(folder/'scores.pt')
    s=predictions['current' if z['refresh'] else 'previous']
    gap=(selected['scores'][slot]-s).abs()
    assert gap.max()<1.e-5
    paths=table(t,fail,length,predictions)
    return dict(selection=digest(folder/'cleanFit131.json'),slots=len(slot),target=float(paths['uniform']['weighted_failure']),
                split=summary,largest_rescore_gap=float(gap.max()),plans=paths,
                metric='Failure indicator only. Fixed starts use population variance, equal simulator work uses asymptotic time times variance. Fixed held-out slot averages over four trials.')


if __name__=='__main__':
    print(json.dumps(report(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
