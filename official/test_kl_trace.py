"""Boundary checks for the unit-weight PPO minibatch recorder."""
import torch

from kl_trace import FIELDS,components,measured,ratio_counts
from test_seed_selection import reject
from kl_report import windows


def simulated():
    x=torch.zeros((2,20,len(FIELDS)),dtype=torch.float64)
    v={k:x[:,:,i] for i,k in enumerate(FIELDS)}
    v['n'].fill_(32768)
    v['local_kl'][0].fill_(.019)
    v['local_kl'][1].fill_(.021)
    v['local_kl'][:,2]=.025
    v['local_kl'][:,3]=.002
    v['local_kl'][:,4]=0.
    v['local_kl'][:,5]=.005
    v['local_kl'][:,6]=.021
    v['local_kl'].copy_(v['local_kl'].float().double())
    v['global_kl'].copy_(v['local_kl'].float().mean(0).double())
    v['arm_shift'].copy_(v['local_kl'])
    lr=float(torch.tensor(1.e-5))
    v['after'].fill_(lr)
    v['before'].fill_(lr)
    high=float(torch.tensor(lr*1.5))
    v['after'][:,3:6]=high
    v['before'][:,4:7]=high
    return x


if __name__=='__main__':
    ratio=torch.tensor([.7,.7,.7,1.,1.3,1.3,1.3,1.])
    adv=torch.tensor([1.,-1.,0.,-1.,1.,0.,-1.,1.])
    assert [int(q) for q in ratio_counts(ratio.log(),ratio*0.,adv,.2)]==[3,3,1,1]
    z=torch.zeros((5,8))
    b=z.clone()
    b[:,6]=2.
    b[:,7]=1.
    s=z+1
    assert [float(a) for a in components((z,s),(b,s))[:4]]==[2.,2.,.5,0.]
    good=simulated()
    measured(good)
    combined=good.repeat(1,100,1)
    combined[0,0,FIELDS.index('below')]=6
    combined[1,0,FIELDS.index('above')]=4
    combined[1,0,FIELDS.index('clipped_high')]=3
    q=windows(measured(combined),100)
    a=q['all']
    assert a['request_up']==100 and a['request_down']==200
    assert a['request_down_near_floor']==a['request_down_exact_floor']==100
    assert a['transitions']==131072000 and a['clipped']==3/131072000 and a['outside']==10/131072000
    assert q['by_epoch'][0]['below']==6 and q['after_first_ten']['below']==0
    assert q['per_ten'][0]['above']==4 and q['by_epoch'][1]['clipped']==0.
    for key in ('n','global_kl','local_kl','clipped_high','before','after','wrist_shift'):
        x=good.clone()
        x[1,0,FIELDS.index(key)]+=1.
        reject(lambda:measured(x))
    print('KL_TRACE_OK')
