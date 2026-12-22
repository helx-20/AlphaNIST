"""Check duplicate ticket indexing, absent rounds and both precision gates."""
import torch
from drift_precision import repeat_frames,compare,distinct_frames


def reject(f):
    try:
        f()
    except AssertionError:
        return
    raise AssertionError('precision error accepted')


def run():
    torch.manual_seed(1)
    nets=[torch.nn.Sequential(torch.nn.Linear(5,16),torch.nn.ReLU(),torch.nn.Linear(16,3))
          for _ in range(2)]
    data=torch.randn(5,8,5)
    r=torch.tensor([0,0,0,1,3,3,4,4])
    l=torch.tensor([7,7,2,0,0,1,3,0])
    t=torch.zeros(len(r),9)
    t[:,1]=r
    t[:,3]=l
    assert distinct_frames(t).tolist()==[2,0,3,4,5,7,6]
    x=data[r,l]
    flat=torch.stack([b(data).softmax(-1)[:,:,1] for b in nets],2)[r,l]
    y=repeat_frames(nets,x,r,l,'cpu',5,8)
    assert y.shape==(8,2)
    torch.testing.assert_close(y,flat)
    assert torch.equal(y[0],y[1])
    wrong=x.clone()
    wrong[0,0]+=4.
    reject(lambda:repeat_frames(nets,wrong,r,l,'cpu',5,8))
    reject(lambda:repeat_frames(nets,x,r,l,'cpu',5,7))
    full=y.clone()
    full[4,0]+=.001
    result=compare(y,y,full,full)
    assert not result['original_passed'] and result['original_cpu_vs_simulator']['changed']==[1,0]
    assert result['simulator_vs_matched_gpu']['changed']==[0,0]
    assert compare(y,y,y,y)['original_passed']
    reject(lambda:compare(y,y+.00001,full,full))
    reject(lambda:compare(y,y,full,y))
    reject(lambda:compare(y,torch.full_like(y,torch.nan),full,full))
    print('DRIFT_PRECISION_OK')


if __name__=='__main__':
    run()
