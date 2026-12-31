import copy
from pathlib import Path
import torch
from pick_kl_trace import parts
from pick_kl_read import merge,summary,bump,f32,START
from pick_kl_build import transform

def bad(fn):
    try:fn()
    except AssertionError:return
    raise AssertionError('expected refusal')

def test():
    torch.manual_seed(583)
    torch.set_num_threads(2)
    a=torch.randn(500,8)
    b=torch.rand(1,8).expand_as(a)+.05
    c=a+torch.randn_like(a)*.02
    d=b*.99
    w=torch.rand(500)
    old=torch.distributions.Normal(a,b)
    new=torch.distributions.Normal(c,d)
    expected=torch.distributions.kl_divergence(old,new).sum(-1)
    x=parts((a,b),(c,d),expected,w)
    assert x['n']==500 and abs(sum(x['dim'])-x['value'])<1e-7
    bad(lambda:parts((a,b),(c,d),expected+.00001,w))
    bad(lambda:parts((a,b),(c,d),expected,w*0))
    assert bump(f32(.0001),f32(.02))==bump(f32(.0001),f32(.005))==f32(.0001)
    for arm in START:
        lr=START[arm]
        data=[]
        for j in range(720):
            k=f32([.003,.02,.025,0][j%4])
            old=[.5]*8
            di=[k if i==3 else 0 for i in range(8)]
            r=dict(n=32768,iter=j//20+1,sub=j%20+1,lr0=lr,lr1=bump(lr,k),dim=di,
                   weight=1.,motion=[t*.5 for t in di],old=old,new=old,value=k,pooled=k)
            data.append(tuple(dict(**r,rank=i) for i in range(2)))
            lr=r['lr1']
        std=summary(merge(data,START[arm]))
        assert std['down']==std['remove'][3]['stop']==180 and not std['remove'][2]['stop']
        assert std['fourth']==1 and std['iterations_with_drop']==36
        for k in data[5][0]:
            u=copy.deepcopy(data)
            if isinstance(u[5][0][k],list):
                u[5][0][k][2]+=1
            else:u[5][0][k]+=9
            bad(lambda:merge(u,START[arm]))
        bad(lambda:merge(data[:719],START[arm]))
        bad(lambda:transform('search_trial.py',arm,b'not-a-family'))
        for base in ('pick88wpickv1','pick88mixedv2'):
            if base.startswith('pick88'+arm) and Path(base).is_dir():
                for name in ('search_trial.py','weighted_ppo.py'):
                    raw=Path(base,name).read_bytes()
                    assert raw!=transform(name,arm,raw)
    print('two 720-row decisions including equality, rank and component corruption passed')


if __name__=='__main__':test()
