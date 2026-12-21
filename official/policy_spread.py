"""Measure policy dispersion and expected action clipping on fixed observations."""
from pathlib import Path
import json
import sys
import torch
from actor_audit import inputs,network,inference,exceed
from failure_compare import KEYS
from guard import limits
from joint_compare import verified
from state_risk import load,digest


def probabilities(mu,std,bound):
    """Independent latent normal coordinates. The gripper is never arm-clipped."""
    assert mu.ndim==2 and mu.shape[1]==8 and std.shape==(8,) and bound.shape==(7,)
    assert (bound>0).all() and (std>0).all() and torch.isfinite(mu).all() and torch.isfinite(std).all()
    m=mu.double()
    s=std.double()
    inside=torch.special.ndtr((bound-m[:,:7])/s[:7])-torch.special.ndtr((-bound-m[:,:7])/s[:7])
    assert ((inside>=0)&(inside<=1)).all()
    return 1-inside.prod(1),torch.special.ndtr(-m[:,7].abs()/s[7])


def describe(mu,std,groups):
    p,flip=probabilities(mu,std,limits('cpu',.9))
    rows={}
    for name,mask in groups.items():
        assert mask.dtype==torch.bool and mask.shape==p.shape and mask.any()
        rows[name]=dict(n=int(mask.sum()),clip=float(p[mask].mean()),
                        gripper_opposite=float(flip[mask].mean()),
                        arm_mean_rms=float(mu[mask,:7].square().mean().sqrt()),
                        grip_abs_mean=float(mu[mask,7].abs().mean()))
    return rows


def crossing(ref,current,groups):
    """Hold either arm means or learned noise fixed. No simulator actions."""
    x,u=ref
    y,v=current
    out={}
    for label,a,b in [('old',x,u),('mean_only',y,u),('std_only',x,v),('new',y,v)]:
        out[label]=describe(a,b,groups)
    return out


def policy(path,model,obs,start_count,n):
    cfg=(path.parent/'params/agent.yaml').read_text().splitlines()
    for value in ('class_name: GaussianDistribution','std_type: scalar','entropy_coef: 0.006'):
        assert sum(s.strip()==value for s in cfg)==1
    data=load(path)
    state=data['actor_state_dict']
    assert int(state['obs_normalizer.count'])==start_count+n*262144
    assert data['iter']==53000+n
    mu,s=inference(model,obs,state)
    h=float(torch.distributions.Normal(torch.zeros_like(s),s).entropy().sum())
    info=dict(sha=digest(path),updates=n,std=s.tolist(),arm_std=float(s[:7].mean()),
              gripper_std=float(s[-1]),entropy=h)
    return info,(mu,s)


def run(root,arms,updates,comparison=None):
    assert tuple(arms) in (('control',),('control','tree')) and updates in range(200,1001,200)
    old=json.loads(Path(__file__).with_name('jointComparison.json').read_text())
    start=Path(Path('stable.path').read_text().strip())
    assert digest(start)==old['stats'][KEYS['start']]['sha']
    obs,groups,sources=inputs(root,digest(start))
    # Use just the 9,600 uniform samples. RJ45 is a subset of those samples.
    groups={k:v for k,v in groups.items() if k in ('uniform','uniform_rj45')}
    assert [int(groups[k].sum()) for k in ('uniform','uniform_rj45')]==[9600,1920]
    model=network(obs)
    n0=8388739072
    first,p0=policy(start,model,obs,n0,0)
    first['observations']=describe(*p0,groups)
    series={}
    crossed={}
    for label in arms:
        left='old_control' if label=='control' else 'old_loss'
        comparisons=[]
        for n in range(200,updates+1,200):
            outputs=[]
            for k in (left,label):
                log=Path(KEYS[k].split('-')[0]+'.log')
                path=verified(log,53000+n)
                row,output=policy(path,model,obs,n0,n)
                if n==1000 and k==left:
                    assert row['sha']==old['stats'][KEYS[k]]['sha']
                series.setdefault(k,[]).append(row)
                outputs.append(output)
            comparisons.append(dict(updates=n,groups=crossing(*outputs,groups)))
        crossed[label]=comparisons
    data=dict(sources=sources,start=first,curves=series,crossovers=crossed)
    if comparison is not None:
        assert updates==1000 and old['bank']==comparison['bank']
        bank=root/'validation8741'
        assert digest(bank/'bank.pt')==comparison['bank']
        observed={}
        # An interim control-only comparison still lists both original baselines.
        if 'old_loss' in comparison['keys'] and 'old_loss' not in series:
            assert tuple(arms)==('control',)
            tag=KEYS['old_loss']
            path=verified(Path(tag.split('-')[0]+'.log'),54000)
            ref,_=policy(path,model,obs,n0,1000)
            assert ref['sha']==old['stats'][tag]['sha']
            series['old_loss']=[ref]
        for k,key in comparison['keys'].items():
            assert key==KEYS[k]
            row=series[k][-1] if k!='start' else first
            assert row['sha']==comparison['stats'][key]['sha']
            d=json.loads((bank/(key+'.json')).read_text())
            assert d['bank']==comparison['bank'] and len(d['trials'])==8
            for j,t in enumerate(d['trials']):
                assert t['sha']==row['sha'] and t['seed']==8741+j and t['factor']==.9
                assert len(t['length'])==2560 and t['excluded']==0
            observed[k]=exceed(d['trials'])
            total=observed[k]['actions']
            observed[k]['fraction']=observed[k]['over_09']/total
        data['bank']=comparison['bank']
        data['validation']=observed
    return data


if __name__=='__main__':
    torch.manual_seed(3810)
    torch.set_num_threads(2)
    args=sys.argv[2:]
    if args[0]=='--progress':
        result=run(Path(sys.argv[1]),args[2:],int(args[1]))
    else:
        report=json.loads(Path(args[0]).read_text())
        result=run(Path(sys.argv[1]),list(report['training']),1000,report)
    print(json.dumps(result,indent=2,allow_nan=False))
