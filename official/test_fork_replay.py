from types import SimpleNamespace
import torch
from fork_replay import same_lane,rolling


class Simulator:
    def __init__(self,n):
        self.env = SimpleNamespace(num_envs=n,device='cpu',get_observations=lambda:self.age)
        self.age = torch.zeros(n,dtype=torch.long)
        self.live=torch.zeros(n,dtype=torch.bool)
        self.end=torch.zeros(n,dtype=torch.long)
        self.start=torch.zeros(n,dtype=torch.long)
        self.reference=torch.zeros(n,dtype=torch.bool)
        self.called=0

    def insert(self,x,ids,obs,protect):
        assert not protect[ids].any()
        self.live[ids]=True
        self.end[ids]=x['lead']
        self.reference[ids]=True
        self.age[ids]=self.start[ids]=x['age']
        self.called+=1
        return torch.zeros(len(ids))

    def state(self,ids):
        return self.age[ids,None].float()

    def restore(self,done):
        pass

    def step(self,env,a):
        self.age+=1
        self.reference &= (a==9.).all(1)
        term = self.live & self.reference & (self.age==self.start+self.end)
        timeout=self.age>=48
        done=term|timeout
        self.live[done]=False
        flags=torch.zeros(len(a),6,dtype=torch.bool)
        flags[:,1]=term
        flags[:,4]=~term & timeout
        self.age[done]=0
        return self.age,done,flags


def test():
    m,n=23,128
    ids=torch.arange(m)
    lead=torch.tensor([5,10,20])[ids%3]
    age=ids*7%(49-lead)
    states=dict(id=ids,lane=ids%5,lead=lead,age=age,control=ids%4==0,
                tape=torch.full((m,20,8),9.),path=(age[:,None]+torch.arange(20)[None])[:,:,None].float())
    def actor(obs,stochastic_output):
        assert stochastic_output
        return torch.randn(n,8)
    sim=Simulator(n)
    a=same_lane(sim,actor,None,states,sim.step,lambda:None,993)
    assert torch.equal(a['length'],lead[a['indices']])
    assert (a['flags'][:,1]).all()
    sim=Simulator(n)
    r=rolling(sim,actor,None,states,sim.step,lambda:None,999,48,interval=4)
    assert (r['length'][:,:30]==(48-age[:,None])).all()
    assert (r['flags'][:,:30,4]).all()
    assert (r['flags'][:,30:,1]==(~states['control'])[:,None]).all()
    assert (r['path_error']>=0).sum()==lead[~states['control']].sum()*2
    assert r['path_error'].max()==0
    assert r['start'].max()>0 and sim.called>1
    for lane in range(n):
        use=r['lanes']==lane
        start=r['start'][use]
        end=start+r['length'][use]
        assert (end.sort().values[:-1]<=start.sort().values[1:]).all()

if __name__=='__main__':
    test()
    print('PASS')
