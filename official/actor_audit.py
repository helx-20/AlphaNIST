"""Offline checkpoint, action and normalization diagnostics for the combined comparison."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from tensordict import TensorDict

from fork_panel import validate
from joint_compare import verified
from state_risk import load,digest


def inputs(root,start):
    """Use actual archived policy and perception inputs. No simulator restart."""
    ref=json.loads(Path(__file__).with_name('branchGate53.json').read_text())
    snapshots=root/'balanced20/branchGate53/sources.pt'
    panel=root/'balanced20/forkMain/panel.pt'
    assert digest(snapshots)==ref['sources_sha']
    assert digest(panel)==ref['config']['reference_panel']
    gate=load(snapshots)
    original=load(panel)
    assert gate['cfg']==ref['config'] and gate['signature']==ref['signature']
    assert gate['cfg']['sha']==original['cfg']['sha']==start
    assert gate['cfg']['arms']==['uniform','safety','equal']
    states=gate['states']
    which=torch.arange(3).view(1,1,3,1).expand(96,5,3,20).flatten()
    task=torch.arange(5).view(1,5,1,1).expand(96,5,3,20).flatten()
    assert torch.equal(task,states['cell']%5)
    assert ((states['fan']==1)==(which==0)).all()
    assert (states['age']>0).all()
    rows,s=original['rows'],original['states']
    validate(rows,s)
    early=(s['lead']==5)&~s['control']&rows['flags'][s['id'],1:4].any(-1)
    samples=[(states,which==0),(states,which==2),(s,early)]
    sizes=[int(m.sum()) for _,m in samples]
    assert sizes==[9600,9600,901]
    def cat(k):
        return torch.cat([v[k][mask] for v,mask in samples])
    obs=TensorDict({k:cat('obs_'+k) for k in ('policy','perception')},batch_size=[sum(sizes)])
    assert obs['policy'].shape==(sum(sizes),150) and obs['perception'].shape==(sum(sizes),2304)
    assert all(torch.isfinite(v).all() for v in obs.values())
    kind=torch.arange(3).repeat_interleave(torch.tensor(sizes))
    rj=cat('cell')%5==4
    groups={}
    for j,group in enumerate(('uniform','guided','before_safety')):
        groups[group]=kind==j
        groups[group+'_rj45']=(kind==j)&rj
    assert int(groups['before_safety_rj45'].sum())==153
    return obs,groups,dict(sources=ref['sources_sha'],panel=ref['config']['reference_panel'])


def network(obs):
    """Instantiate the pinned feedforward actor on CPU, including its input normalizer."""
    from isaaclab_tasks.contrib.nist.config.agents.models import SimBaModel
    enc=dict(perception=dict(class_name='isaaclab_tasks.contrib.nist.config.agents.models:MLPEncoder',
                             output_dim=128,hidden_dims=[256],activation='elu',last_activation='elu'))
    noise=dict(class_name='GaussianDistribution',std_type='scalar',init_std=1.)
    return SimBaModel(obs[:2],dict(actor=['policy','perception']),'actor',8,activation='swish',
                      obs_normalization=True,encoder_cfg=enc,distribution_cfg=noise).eval()


@torch.inference_mode()
def inference(model,obs,params,normalizer=None):
    """Replace only the empirical observation buffers in a temporary CPU model."""
    p=dict(params)
    if normalizer is not None:
        for k in ('count','_mean','_var','_std'):
            name='obs_normalizer.'+k
            p[name]=normalizer[name]
    model.load_state_dict(p,strict=True)
    assert not model.training
    output=torch.cat([model(batch) for batch in obs.split(1024)])
    assert output.shape==(len(obs),8) and torch.isfinite(output).all()
    result=model(obs[:32],stochastic_output=True)
    assert result.shape==(32,8) and torch.isfinite(result).all()
    torch.testing.assert_close(model.output_mean,output[:32],rtol=3e-5,atol=3e-5)
    std=p['distribution.std_param']
    assert (std>0).all() and torch.equal(model.output_std,std.expand(32,8))
    return output.double(),std.double()


def shifts(base,current):
    """Compare matching channels using the reference observation standard deviation."""
    scale=base['obs_normalizer._std'].double()
    assert (scale>0).all()
    out={}
    for label in ('mean','std'):
        k='obs_normalizer._'+label
        a=((current[k].double()-base[k].double())/scale).abs().flatten()
        out[label]=dict(median=float(torch.quantile(a,.5)),p95=float(torch.quantile(a,.95)),max=float(a.max()))
    return out


def differences(base,current,swapped,groups):
    """Common Gaussian innovations. Report RMS per arm dimension in reference noise units."""
    x,u=base
    y,v=current
    z,alt=swapped
    assert torch.equal(v,alt) and x.shape==y.shape==z.shape and x.shape[1]==8
    assert u.shape==v.shape==(8,) and (u>0).all() and (v>0).all()
    def square(delta):
        return (delta[:,:7]/u[:7]).square().mean(1)
    mean=square(y-x)
    normalizer=square(y-z)
    residual=square(z-x)
    spread=float(((v[:7]-u[:7])/u[:7]).square().mean())
    out={}
    for key,mask in groups.items():
        assert mask.dtype==torch.bool and mask.shape==(len(x),) and mask.any()
        a,b,c=(float(t[mask].mean()) for t in (mean,normalizer,residual))
        out[key]=dict(n=int(mask.sum()),mean_rms=a**.5,swap_rms=b**.5,after_swap_rms=c**.5,
                      noise_rms=spread**.5,common_noise_rms=(a+spread)**.5)
    return out


def rates(lines,n,final):
    """End of each PPO update. Intermediate minibatch learning rates are unobserved."""
    pairs=[(int(z.split()[1]),float(z.split(' lr ')[1])) for z in lines if z.startswith('AUDIT ')]
    values=[v for t,v in pairs if t<=32*n]
    assert [t for t,v in pairs if t<=32*n]==list(range(32,32*n+1,32))
    # AUDIT is just before update(). Use the next entry and the final optimizer
    # state. Cross-check every post-update value against the rounded runner log.
    a=np.array(values[1:]+[final],dtype=float)
    printed=[float(z.split()[-1]) for z in lines if z.strip().startswith('Learning rate:')][:n]
    assert len(printed)==n and n>0 and n%250==0 and (a>0).all() and np.isfinite(a).all()
    np.testing.assert_allclose(a,printed,rtol=5.1e-4,atol=0.)
    return dict(mean=float(a.mean()),min=float(a.min()),max=float(a.max()),last=final,
                by_250=a.reshape(-1,250).mean(1).tolist())


def exceed(rows):
    """An action counts once when any raw arm component would exceed the indicated cap."""
    total=sum(sum(r['length']) for r in rows)
    counts=np.array([r['raw_over_09_10'] for r in rows])
    assert total>0 and counts.shape==(len(rows),2) and (counts[:,1]>=0).all()
    assert all(hi<=lo<=sum(r['length']) for (lo,hi),r in zip(counts,rows,strict=True))
    return dict(actions=total,over_09=int(counts.sum(0)[0]),over_10=int(counts.sum(0)[1]))


def run(root,report):
    train=json.loads(Path(__file__).with_name('target20.json').read_text())
    bank=root/'validation8741'
    assert digest(bank/'bank.pt')==report['bank']==train['bank']
    keys=dict(report['keys'],tree='TargetTreeStableA-54000')
    stats={**train['stats'],**report['stats']}
    obs,groups,sources=inputs(root,stats[keys['start']]['sha'])
    model=network(obs)
    models={}
    weights={}
    outputs={}
    for name,key in keys.items():
        stem,it=key.split('-')
        n=int(it)-53000
        f=Path(stem+'.log')
        path=verified(f,int(it)) if n else Path(Path('stable.path').read_text().strip())
        sha=digest(path)
        assert sha==stats[key]['sha']
        cfg=(path.parent/'params/agent.yaml').read_text().splitlines()
        fields=[s.strip() for s in cfg]
        for value in ('obs_normalization: true','encoder_normalization: false','activation: swish'):
            assert fields.count(value)==2
        for value in ('class_name: GaussianDistribution','std_type: scalar','schedule: adaptive',
                      'desired_kl: 0.01','normalize_advantage_per_mini_batch: false'):
            assert fields.count(value)==1
        data=load(path)
        assert data['iter']==int(it)
        w=data['actor_state_dict']
        for k in ('_mean','_var','_std','count'):
            label='obs_normalizer.'+k
            assert torch.equal(w[label],data['critic_state_dict'][label])
        assert w['obs_normalizer._std'].shape==(1,150)
        torch.testing.assert_close(w['obs_normalizer._std'],w['obs_normalizer._var'].sqrt())
        count=int(w['obs_normalizer.count'])
        if n:
            assert count==models['start']['observations']+n*262144
        else:
            assert name=='start' and count>0
        raw=json.loads((bank/(key+'.json')).read_text())
        assert raw['bank']==report['bank'] and len(raw['trials'])==8
        for j,r in enumerate(raw['trials']):
            assert r['sha']==sha and r['seed']==8741+j and r['factor']==.9 and r['excluded']==0
            assert len(r['length'])==2560 and min(r['length'])>=1 and max(r['length'])<=375
        out=inference(model,obs,w)
        weights[name]=w
        outputs[name]=out
        std=out[1]
        last,={g['lr'] for g in data['optimizer_state_dict']['param_groups']}
        models[name]=dict(sha=sha,iterations=n,observations=count,learned_std=std.tolist(),
                          mean_std=float(std.mean()),arm_std=float(std[:7].mean()),
                          learning_rate=rates(f.read_text().splitlines(),n,last) if n else None,
                          validation_exceed=exceed(raw['trials']))
    pairs={}
    for ref,arm in [('start','control'),('control','tree'),('control','loss'),('control','draw'),
                    ('loss','draw'),('loss','extended'),('control','extended')]:
        if arm not in models:
            continue
        swapped=inference(model,obs,weights[arm],weights[ref])
        pairs[arm+'_vs_'+ref]=dict(observation=shifts(weights[ref],weights[arm]),
                                   actions=differences(outputs[ref],outputs[arm],swapped,groups))
    return dict(bank=report['bank'],sources=sources,models=models,pairs=pairs)


if __name__=='__main__':
    torch.manual_seed(3810)
    torch.set_num_threads(2)
    report=json.loads(Path(sys.argv[2]).read_text())
    print(json.dumps(run(Path(sys.argv[1]),report),indent=2,allow_nan=False))
