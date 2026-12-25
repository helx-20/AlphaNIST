"""Exhaust the discrete gate and check chronology on generated training code."""
from copy import deepcopy
from pathlib import Path
import math
import subprocess
import sys
from tempfile import TemporaryDirectory
from sprint_build import make,overlay,BASE
from sprint_gate import decide_cap,choice,NAMES,LIMITS,FORMAL,PAIRS,CODE,tag
from capacity_order import SOURCES,parameters
from renew_build import make as previous


def reject(f):
    try:
        f()
    except (ValueError,KeyError,AssertionError):
        return
    raise AssertionError('unexpected acceptance')


def gates():
    r=dict(mode='formal',version=CODE,count=288,trial='p',decision='d',source='old8',early=8,
           arms=list(NAMES),records=[dict(index=i,rank=j) for _,k in FORMAL for i in range(k,k+96) for j in (0,1)])
    scale=dict(degenerate=[False]*10,base=9.,defined=True,invalid=0,
               differences={tag(NAMES,i,j):dict(joint=[-.4,-.1]) for i,j in PAIRS})
    raw=deepcopy(scale)
    adam=deepcopy(scale)
    z=r['stats']=dict(reps=10000,seed=7626125,invalid=0,family=10,viable=['cap4','cap8','cap32'],
                      best='cap4',scales=dict(raw=raw,adam=adam))
    def check():
        return decide_cap(r,'old8','d')
    assert check()==4
    raw['differences']['cap8_minus_cap16']['joint'][1]=-.2
    reject(check)
    z['best']='cap8'
    assert check()==8
    adam['differences']['cap8_minus_none']['joint']=[0.,.4]
    assert check()==8
    adam['differences']['cap8_minus_none']['joint'][0]=.0001
    reject(check)
    z.update(best='cap4',viable=['cap4','cap32'])
    assert check()==4
    for i in (0,3):
        raw['differences'][tag(NAMES,i,-1)]['joint'][1]=0.
    z.update(best=None,viable=[])
    assert check()==16
    for key,value in [('count',287),('decision','x'),('records',r['records'][::-1]),('early',32),
                      ('source','new8'),('mode','pilot')]:
        reject(lambda:decide_cap(dict(r,**{key:value}),'old8','d'))
    for key,value in [('invalid',1),('family',9),('seed',0),('viable',None),('reps',100)]:
        reject(lambda:decide_cap(dict(r,stats=dict(z,**{key:value})),'old8','d'))
    for key,value in [('degenerate',[False]*9+[True]),('defined',False),('base',0),('invalid',1)]:
        reject(lambda:decide_cap(dict(r,stats=dict(z,scales=dict(
            raw=raw,adam=dict(adam,**{key:value})))),'old8','d'))
    raw['differences']['cap4_minus_none']['joint'][1]=math.nan
    reject(check)


CASES=r"""
from types import SimpleNamespace as S
import torch
import sys
sys.path.insert(0,sys.argv[1])
from renew_split import allocate
from renew_rank import score,FIT
from renew_plan import RULE,TAG,LIMIT
from fork_returns import ForkReturns
from fresh_split import check_fresh,check_reward
import renew_rank as r
import fork_head
assert LIMIT==int(sys.argv[2]) and RULE=='price' and TAG=='sprint' and FIT==sys.argv[3]
age=torch.tensor(90*[0]+[7,8,24,31,32,128,129,36,38]+60*[64])
task=age%5
w=torch.ones(len(age))
w[97]=.5
low=int(sys.argv[4])
u=torch.zeros(len(age),267,dtype=torch.double)
u[:,258]=.6
u[:,-5]=age.clamp(32,128)/128.
r.representation=lambda *args:u
def predict(params,f):
    v=age.clamp((8 if sys.argv[5]=='1' else 32),128)/128.
    assert torch.equal(f[:,-5],v) and torch.equal(f[:,258],u[:,258])
    ans=torch.ones((len(age),2),dtype=torch.double)
    ans[:,0]=100.
    ans[98,0]=0.
    return ans
fork_head.predict_xy=predict
y,_,_=score('price',dict(model=None,params=None),None,age,age,age,torch.ones_like(w))
def choose(q):
    return allocate(task,age,w,q,torch.Generator(),LIMIT,restricted=True)[0]
p=choose(y)
expected=[i for i,a in enumerate(age.tolist()) if low<=a<=128 and i not in (97,98)]
assert p.src.tolist()==expected[:LIMIT] and (age[p.dst]==0).all()
assert len(choose(y*0).src)==0
# One split at time 24, shared prefix born after transition 15.
if low==8:
    a=torch.tensor([8,0,0,7])
    p,quota=allocate(a%5,a,torch.ones(4),torch.ones(4),torch.Generator(),LIMIT,restricted=True)
    assert p.src.tolist()==[0] and len(p.dst)==1
    lane=int(p.dst[0])
    s=S(step=24,num_transitions_per_env=32)
    s.values=torch.zeros(32,4,1)
    s.rewards=torch.zeros_like(s.values)
    s.dones=torch.zeros_like(s.values,dtype=torch.bool)
    s.returns=torch.zeros_like(s.values)
    s.dones[15,0]=1
    s.dones[23,1:3]=1
    s.dones[31]=1
    s.rewards[15,0]=1.
    s.rewards[23,lane]=1.
    s.rewards[31,lane]=1.
    alg=S(storage=s,gamma=.995,lam=.9,normalize_advantage_per_mini_batch=False,
          critic=S(is_recurrent=False))
    f=ForkReturns(alg)
    v=check_fresh(s,p.dst,24)
    f.record(24,p)
    check_reward(s,p.dst,24,v)
    s.step=32
    f.estimate(torch.zeros(4,1))
    rho=alg.gamma*alg.lam
    for t in range(32):
        want=(rho**(15-t) if t<16 else .5*rho**(31-t) if t<24 else 0.)
        assert abs(float(s.returns[t,0])-want)<2e-6
        assert abs(float(s.returns[t,lane])-rho**((23 if t<24 else 31)-t))<2e-6
    assert f.copies==1 and f.rollouts==1 and not f.edges
"""


def pins(repo):
    original,_=previous(repo,'price','price',20)
    for source in SOURCES:
        for cap in LIMITS:
            cfg=choice(source,cap)
            assert cfg['limit']=={4:5,8:10,16:20,32:40}[cap]
            if source=='old32' and cap==16:
                assert not cfg['train']
                reject(lambda:overlay(original,repo/'official',dict(cfg,train=True)))
                continue
            assert cfg['train']
            reject(lambda:overlay(original,repo/'official',dict(cfg,limit=3)))
            result=overlay(original,repo/'official',cfg)
            assert result['fork_returns.py']==original['fork_returns.py']
            assert result['weighted_ppo.py']==original['weighted_ppo.py']
            assert result['commit_guard.py']==original['commit_guard.py']
            if cap!={'new8':32,'old8':8,'old32':4,'new32':16}[source]:
                continue
            full,report=make(repo,cfg)
            assert result==full and report['base']==BASE and report['age']==cfg['age']
            with TemporaryDirectory() as d:
                (Path(d)/'five_terms').mkdir()
                for k,b in result.items():
                    (Path(d)/k).write_bytes(b)
                subprocess.run([sys.executable,'-c',CASES,d,str(cfg['limit']),cfg['scorer'],
                                str(cfg['age']),str(parameters(source)[0])],check=True)


if __name__=='__main__':
    gates()
    pins(Path(__file__).resolve().parents[1])
    print('SPRINT_BUILD_OK 16 4')
