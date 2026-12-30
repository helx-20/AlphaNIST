"""Verify bank identity, task order, replication and paired schedule without simulator access."""
import sys
from pathlib import Path
from ease_replay import panel,mode,LANES,SEEDS,LEVELS,OBSERVER,BASE,digest
import torch


def check(root):
    assert digest(BASE/'follow_replay.py')==OBSERVER
    assert [LEVELS[k] for k in mode(0)]==[1.,.5,1.]
    assert [LEVELS[k] for k in mode(1)]==[1.,1.,.5]
    for phase,n in [('pilot',2),('formal',40)]:
        samples=[]
        for j,(b,sig,seed,i,src) in enumerate(panel(root,phase)):
            assert seed==SEEDS[j//8] and i==j%8
            assert torch.equal(b['cells'][src].long()%5,torch.arange(LANES)//512)
            assert sorted(mode(j))==[0,2,4] and (mode(j)[1]==2)==(j%2==0)
            samples.extend((src+(j//8)*8192).tolist())
        assert len(samples)==n*2560
        if n==40:
            assert len(set(samples))==37530
        print(phase,n,len(samples),len(set(samples)))


if __name__=='__main__':
    check(Path(sys.argv[1]))
