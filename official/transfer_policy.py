"""Apply the locked 72k adjustment, with no change in amplitude, to the later open-entropy model."""
from pathlib import Path
import torch
import steer_policy as original
from sense_actor import head,FORK,BUNDLE

BASE='717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa'
AMPS={'vplus84':2}


class Adjustment(original.Adjustment):
    def __init__(self,alg,model,dev,work,key):
        from fork_head import load_frozen
        from sensitivity_read import digest
        assert key in AMPS and digest(model)==BASE
        self.code=key
        self.a=AMPS[key]
        self.critic=alg.critic
        self.critic.load_state_dict(torch.load(model,map_location=dev,weights_only=False)['critic_state_dict'],strict=True)
        self.critic.eval()
        self.risk=load_frozen(work/'anchor85pilot/forkhead76.pt',FORK,dev)['model']
        self.params=head(work/'Sensitivity88v1Sealed.pt',dev)
        self.sd=None


def wrap(src):
    old=original.wrap(src)
    line='from steer_policy import Adjustment'
    assert old.count(line)==1
    return old.replace(line,'from transfer_policy import Adjustment')


if __name__=='__main__':
    from hashlib import sha256
    source=Path(__file__).with_name('evaluate.py')
    assert sha256(source.read_bytes()).hexdigest()=='310fa6c92500076645eccd835138dd66ad4358b98ee0e55330ac05e3bc0e3502'
    entry=wrap(source.read_text())
    print('ADJUSTMENT_OPERATOR',sha256(entry.encode()).hexdigest(),flush=True)
    exec(compile(entry,str(source),'exec'),dict(__name__='__main__',__file__=str(source)))
