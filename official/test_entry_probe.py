"""Confirm that only the first of four inputs is retained, including on reuse."""
from pathlib import Path
from entry_probe import source,digest,BASE
import torch
import warp as wp
import sys
from target_trace import write_first,next_action


def test():
    wp.init()
    p=wp.zeros((1,),dtype=wp.int32,device='cpu')
    z=wp.zeros((2560,9),dtype=wp.float32,device='cpu')
    for r in (0,1):
        p.zero_()
        x=torch.arange(2560*9,dtype=torch.float32).view(2560,9)+r
        for u in range(4):
            a=wp.from_torch(x+u)
            wp.launch(write_first,dim=(2560,9),inputs=[a,p,z],device='cpu')
            wp.launch(next_action,dim=1,inputs=[p],device='cpu')
        assert torch.equal(x,wp.to_torch(z)) and wp.to_torch(p).item()==4
    assert digest(BASE/'target_trace.py')=='e87aa7ea066502dbaa1e72e5dbf3226fde42030bd83384739a62cbed440d4360'
    assert digest(BASE/'entry_probe.py')=='17a2ddb1d0cab4ed203c6873d8aea458272d768a2a4253ca0578914813ece7b5'
    for phase,n in [('pilot',2),('formal',40)]:
        assert sum(1 for _ in source(Path(sys.argv[1]),phase))==n
    print('first write, reuse, both sets of first commands OK')


if __name__=='__main__':
    test()
