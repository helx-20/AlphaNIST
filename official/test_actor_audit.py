"""Check the offline normalization swap and the common-noise decomposition."""
import math
import torch
from tensordict import TensorDict
from actor_audit import network,inference,differences,shifts,exceed,rates


def test():
    torch.manual_seed(6401)
    torch.set_num_threads(1)
    obs=TensorDict(dict(policy=torch.randn(80,150),perception=torch.randn(80,2304)),batch_size=[80])
    net=network(obs)
    a={k:v.clone() for k,v in net.state_dict().items()}
    b={k:v.clone() for k,v in a.items()}
    b['obs_normalizer._mean'].fill_(.3)
    b['obs_normalizer._std'].fill_(2.)
    b['obs_normalizer._var'].fill_(4.)
    b['distribution.std_param'].fill_(1.25)
    reference=inference(net,obs,a)
    modified=inference(net,obs,b)
    swap=inference(net,obs,b,a)
    assert torch.equal(swap[0],reference[0])
    assert torch.equal(swap[1],modified[1]) and not torch.equal(swap[1],reference[1])
    assert torch.all(b['obs_normalizer._std']==2)
    # Independently transform the observed state to undo b's mean/scale.
    adjusted=obs.clone()
    eps=net.obs_normalizer.eps
    adjusted['policy']=.3+obs['policy']*((2+eps)/(1+eps))
    y,_=inference(net,adjusted,b)
    torch.testing.assert_close(y,swap[0],atol=1e-5,rtol=1e-5)
    q=shifts(a,b)
    assert math.isclose(q['mean']['max'],.3,abs_tol=1e-6) and q['std']['max']==1
    g={'all':torch.ones(80,dtype=torch.bool)}
    d=differences(reference,modified,swap,g)['all']
    assert d['mean_rms']==d['swap_rms']>0 and d['after_swap_rms']==0
    assert d['noise_rms']==.25
    # Signed innovations with exact zero mean and unit variance. The gripper
    # can change by any amount without affecting a seven-arm-coordinate result.
    x,u=reference
    y,v=(t.clone() for t in modified)
    y[:,7]+=12
    v[7]+=5
    exact=torch.stack([(x[:,:7]+s*u[:7])-(y[:,:7]+s*v[:7]) for s in (-1,1)])
    value=float((exact/u[:7]).square().mean().sqrt())
    assert math.isclose(value,d['common_noise_rms'],rel_tol=1e-12)
    assert differences((x,u),(y,v),(x,v),g)['all']==d


def logs():
    rows=[dict(length=[1,3],raw_over_09_10=[2,0]),dict(length=[5,8],raw_over_09_10=[6,1])]
    assert exceed(rows)==dict(actions=17,over_09=8,over_10=1)
    lines=[]
    lr=5e-5
    for i in range(1,501):
        lines.append(f'AUDIT {32*i} [0, 1] lr {lr}')
        lr=1e-5 if i<=250 else 2e-5
        lines.append(f'    Learning rate: {lr:.4g}')
    assert math.isclose(rates(lines,250,1e-5)['mean'],1.e-5)
    assert math.isclose(rates(lines,500,2e-5)['mean'],1.5e-5)
    for bad in (lines[1:],lines[::-1],lines+[lines[0]],lines[:-1]+['Learning rate: 3e-5']):
        try:
            rates(bad,500,2e-5)
        except AssertionError:
            continue
        raise AssertionError('Incorrect learning-rate history accepted')


if __name__=='__main__':
    test()
    logs()
    print('PASS')
