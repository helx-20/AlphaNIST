"""Test bitwise delivery for variable-length sequences in both lane arrangements."""
from pathlib import Path
import sys,torch
from tape_replay import digest,panel,actions,permutation,SHIFTS,LANES,BLOCK


def validate(root):
    total=0
    batches=0
    for b,_,_,_,src,n,cmd in panel(root,'formal'):
        mask=torch.arange(int(n.max()))[None,:]<n[:,None]
        total+=len(cmd)
        batches+=1
        assert torch.equal(b['cells'][src]%5,torch.arange(LANES)//BLOCK)
        for shift in set(SHIFTS):
            order=permutation(torch,shift)
            assert torch.equal(order//BLOCK,torch.arange(LANES)//BLOCK)
            assert int((order==torch.arange(LANES)).sum())==(0 if shift else LANES)
            signal=actions(torch,n,cmd,order).transpose(0,1)[order.argsort()]
            assert torch.equal(signal[mask],cmd)
            assert signal[~mask][:,:7].count_nonzero()==0 and (signal[~mask][:,7]==1.).all()
    assert batches==40
    print('PASS',LANES*batches,total)


if __name__=='__main__':
    torch.set_num_threads(2)
    validate(Path(sys.argv[1]))
