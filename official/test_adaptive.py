from types import SimpleNamespace
import torch
import json
from adaptive_launch import describe,wrap_step,START_LR,OFFICIAL,check_parent
from adaptive_audit import initial,partition,rows


def reject(f,*args):
    try:
        f(*args)
    except AssertionError:
        return
    raise AssertionError('accepted an invalid record')


def test():
    bar='reset_accumulator:  69%|██████▉   | 5686/8192 [00:05<00:01, 1697.56it/s]'
    assert rows([bar+'CAP 0.0','CAP 0.0'],'CAP')==['0.0','0.0']
    assert rows([bar+'CAP 0.9'],'CAP')==['0.9']
    reject(rows,['arbitrary text CAP 0.0'],'CAP')
    reject(rows,['CAP 0.9CAP 0.0'],'CAP')
    log=[]
    env=SimpleNamespace()
    def guarded(x):
        log.append(('guard',x))
        return x+1
    env.step=guarded
    wrap_step(env,lambda:log.append(('pre',0)))
    assert env.step(5)==6 and env.step is guarded and env.step(6)==7
    assert log==[('pre',0),('guard',5),('guard',6)]
    c=torch.arange(8192)%35
    slots=torch.arange(4096)
    age=slots%350
    size=torch.zeros_like(c)
    rates=size.float()
    rec=describe(slots,c,c[slots],age,size,rates)
    rec.update(bank='3d'*32,seed=68,model=OFFICIAL,lr=START_LR,adam=1080020,observations=8650883072)
    initial(json.loads(json.dumps(rec)),68)
    for k in ('nonzero','missing','completed','adam','observations','max_age','lr','model'):
        reject(initial,{**rec,k:0 if rec[k] else 1},68)
    for wrong in (dict(min_age=0,nonzero=4096),dict(min_age=12,nonzero=1),
                  dict(first=[-1,4097,0,0,0]),dict(nonzero=1.0),dict(catalog=[1,1,1,1,8188]),
                  dict(first=[1.,1,1,1,4092]),dict(distinct=2),dict(missing=False)):
        reject(initial,{**rec,**wrong},68)
    initial({**rec,'min_age':1,'nonzero':4096},68)
    reject(describe,slots,c,c[slots]+1,age,size,rates)
    reject(describe,slots,c,c[slots],age,size+1,rates)
    reject(describe,slots,c,c[slots],age+1,size,rates)
    steps={i:dict(step=torch.tensor(1080020.)) for i in range(45)}
    opt=SimpleNamespace(state=steps,param_groups=[dict(lr=START_LR)])
    net=SimpleNamespace(obs_normalizer=SimpleNamespace(count=8650883072))
    alg=SimpleNamespace(optimizer=opt,learning_rate=START_LR,actor=net,critic=net,gamma=.995,
        lam=.9,entropy_coef=.006,desired_kl=.01,num_learning_epochs=5,num_mini_batches=4,
        storage=SimpleNamespace(num_transitions_per_env=32))
    check_parent(alg)
    steps[0]['step']-=1
    reject(check_parent,alg)
    n=3200*8192//5
    x=[[n,80,60,18,61] for _ in range(5)]
    stats=[dict(steps=n,done=80,step_ess=n,done_ess=80,weighted_steps=n,failed=20,
                weighted_failed=20,min_w=1.,mean_w=1.) for _ in range(5)]
    lines=lambda:['FIVE_WINDOW 3200 '+repr(x),'RISK_WINDOW 3200 '+repr(stats)]
    assert partition(lines(),100)==[dict(at=54100,by_task=x)]
    reject(partition,lines(),200)
    stats[1]['weighted_failed']=15
    reject(partition,lines(),100)
    print('ADAPTIVE_AUDIT_OK')


if __name__=='__main__':
    test()
