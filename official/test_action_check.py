"""Replay staggered first terminations, including endings exactly at the storage edge."""
import sys
from types import SimpleNamespace
import torch
import numpy as np
from action_signal import Contrast, ARMS
sys.modules['target_training']=SimpleNamespace(fingerprint=None)
from action_check import signal


def run():
    moves=np.array([[t,2*i,2*i+1] for k in range(2) for t in (32*k+8,32*k+16,32*k+24) for i in range(6)])
    u,v=np.array([1,7,8,9,16,25]),np.array([32,4,6,5,11,24])
    def interval(at,ticks,t,i):
        use=np.where(i%2,v[i//2],u[i//2])
        left=32-t%32
        return np.minimum(use,left),use<=left
    # Use distinct lanes below to keep the example chronological.
    for h in range(len(moves)):
        moves[h,1:]=[2*h,2*h+1]
    def sample(at,ticks,t,i):
        return interval(at,ticks,t,i%12)
    for name in ARMS:
        sys.modules['renew_plan']=SimpleNamespace(TAG=name)
        a=Contrast(4096,64,'cpu',name)
        for h in range(64):
            k=moves[moves[:,0]==h]
            if len(k):
                a.begin(h,torch.tensor(k[:,1]),torch.tensor(k[:,2]))
            end=torch.zeros(4096,dtype=torch.bool)
            clean=end.clone()
            for q,(t,i,j) in enumerate(moves):
                for idx,r in [(i,u[q%6]),(j,v[q%6])]:
                    if t+r-1==h:
                        end[idx]=True
                        clean[idx]=bool(idx%2)
            a.end(h+1,end,clean)
            if h%32==31:
                a.apply(torch.randn(32,4096,1),torch.rand(4096))
        export=a.export()
        result=signal(export,moves,64,None,sample)
        assert result['tag']==name and result['examples']==[0,1]
        export['examples'][0]['after'][11,-1,0]+=1
        try:
            signal(export,moves,64,None,sample)
        except AssertionError:
            pass
        else:
            raise AssertionError('unrelated lane was modified')
    print('all four independent credit replays passed')


if __name__=='__main__':
    torch.set_num_threads(2)
    run()
