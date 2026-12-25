"""Build a tiny tape with exact edge terminations, swapped sides and bad clock readings."""
import numpy as np
import torch
from stop_extract import CLOCK,PRICE,observations


class Toy:
    weight=np.array([.25,.75])
    slot=np.array([1,0])
    def at(self,t,src):
        assert src.tolist()==[1,0]
        self.start=t-np.array([13,24])
        return src


def run():
    j=Toy()
    panels=[]
    flags=[]
    offset=[]
    for t in CLOCK:
        u=dict(t=t,src=torch.tensor([1,0]),ages=torch.tensor([24,13]))
        u['pred']=torch.tensor([[[0.,0.],[5000.,6.]],[[0.,0.],[13000.,9.]]],dtype=torch.float64)
        u['scores']=torch.zeros((2,2),dtype=torch.float64)
        u['scores'][:,1]=torch.tensor(j.weight[j.slot]**2)*u['pred'][:,1,0]-PRICE*u['pred'][:,1,1]
        panels.append(u)
        flags.extend([(True,False),(True,True)])
        offset.extend([32-t%32]*2)
    off=np.array(offset)
    z=np.array([[0,0],[5,32]]*len(CLOCK))+off[:,None]
    s=np.maximum(z[:,None,:]-off[:,None,None]-np.arange(3)[None,:,None]*32,0.).mean(2)
    r=s[:,:,None]*np.array([1.,3.])
    y=np.column_stack([z.mean(1),np.ones((len(z),2))])
    a=y[:,None,:]-np.concatenate([s[:,:,None],r],2)
    t=dict(panels=panels,steps=torch.tensor(z),residual=torch.tensor(r))
    d=(np.array(flags),off,y,a)
    got=observations(t,j,d)
    np.testing.assert_array_equal(got[2],[[0,0,0],[2,0,0]]*len(CLOCK))
    again=observations(dict(t,steps=torch.tensor(z[:,::-1].copy())),j,d)
    for p,q in zip(got,again,strict=True):
        np.testing.assert_array_equal(p,q)
    def check_bad():
        try:
            observations(t,j,d)
        except AssertionError:
            return
        raise AssertionError('corrupt onset record accepted')
    panels[0]['ages'][0]+=1
    check_bad()
    panels[0]['ages'][0]-=1
    panels[-1]['scores'][0,1]-=1.
    check_bad()
    print('Source weights and forecast columns, terminal edges, both orientations and corrupted onset OK')


if __name__=='__main__':
    run()
