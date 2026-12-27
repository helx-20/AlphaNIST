from pathlib import Path
import torch
from cap_instrument import FirstCross,instrument


def test_cross():
    ref=torch.zeros((6,8))
    ref[0,6]=-1.1
    ref[1,7]=500.
    ref[2,:7]=1.
    ref[3,:]=2.
    ref[4,:]=-1.01
    ref[5,1]=2.
    x=FirstCross(len(ref),torch.ones(7))
    a=ref.clone()
    state=torch.get_rng_state()
    x.add(a,torch.tensor([1,1,1,0,1,1],dtype=torch.bool),1)
    torch.testing.assert_close(a,ref)
    a[2,0]=a[2,2]=-1.5
    x.add(a,torch.tensor([1,1,1,0,0,0],dtype=torch.bool),2)
    assert x.record(torch.tensor([1,1,1,1,1,0],dtype=torch.bool),torch.tensor([2,2,2,1,1,1]))==[
        [1,64],[0,0],[2,5],[0,0],[1,127]]
    assert torch.equal(state,torch.get_rng_state())
    instrument(Path(__file__).with_name('evaluate.py'))


if __name__=='__main__':
    test_cross()
    print('first trigger verified')
