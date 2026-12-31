"""The monitor must detect any live material error, ignoring reset lanes only after their stop."""
from pathlib import Path
import sys
import torch
import restore_mu as m


def reject(cb):
    try:cb()
    except AssertionError:return
    raise AssertionError('expected rejection')


def synthetic(trip=None):
    n=torch.arange(m.WIDTH)%375+1
    goal=torch.arange(2*m.WIDTH,dtype=torch.float32).reshape(m.WIDTH,2)
    observed=goal[:,None,:].expand(-1,2,-1).clone()
    class Env:
        device='cpu'
        i=0
        def get_observations(self):return None
        def step(self,_):
            self.i+=1
            observed[n==self.i]=0
            return None,None,n==self.i,None
    hook=m.Monitor(Env(),lambda:observed,goal,torch)
    for i in range(375):
        if trip and i==trip[0]:observed[trip[1],trip[2],trip[3]]+=1
        hook.step(None)
    x=hook.checked(torch,n)
    assert x['live'].sum()==n.sum()
    reject(lambda:hook.checked(torch,n.roll(1)+1))


def main():
    torch.set_num_threads(1)
    z,k=m.prior(Path(sys.argv[1]),torch)
    assert z.shape==k.shape==(m.LANES,2)
    assert torch.equal(k[:,0]-k[:,1],torch.ones(m.LANES,dtype=k.dtype))
    assert m.digest(m.BASE/'ease_replay.py')==m.SOURCE and m.digest(m.BASE/'RESTORE_MU_PLAN_CN.md')==m.PLAN
    order=[m.mode(i) for i in range(40)]
    assert order==[(0,2,3,1),(2,0,1,3)]*20
    synthetic()
    synthetic((1,0,1,1))
    for t in [0,173,374]:
        for table in [0,1]:
            for part in [0,1]:
                reject(lambda:synthetic((t,t,table,part)))
    print('startup archive, 40 schedules, live and expired lanes, 12 material mutations OK')


if __name__=='__main__':main()
