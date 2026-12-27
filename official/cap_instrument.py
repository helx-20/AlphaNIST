"""Instrument one isolated copy of the frozen evaluator. Observe only the first episode."""
from hashlib import sha256
from pathlib import Path
import sys
import torch

EVAL='310fa6c92500076645eccd835138dd66ad4358b98ee0e55330ac05e3bc0e3502'


class FirstCross:
    def __init__(self,n,bound):
        assert bound.shape==(7,)
        self.bound=bound
        self.bits=2**torch.arange(7,device=bound.device)
        self.first=torch.zeros(n,dtype=torch.long,device=bound.device)
        self.mask=torch.zeros_like(self.first)

    def add(self,actions,alive,step):
        assert actions.shape==(len(self.first),8) and alive.shape==self.first.shape
        above=(actions[:,:7].abs()>self.bound)
        now=above.any(1)&alive&(self.first==0)
        self.first.masked_fill_(now,step)
        self.mask.copy_(torch.where(now,(above*self.bits).sum(1),self.mask))

    def record(self,keep,length):
        assert ((self.first>0)==(self.mask>0)).all() and (self.first<=length).all()
        return torch.stack((self.first[keep],self.mask[keep]),1).tolist()


def instrument(path):
    data=path.read_bytes()
    assert sha256(data).hexdigest()==EVAL
    text=data.decode()
    for target,extra in (
       ('    torch.manual_seed(seed+50000)', '    from cap_instrument import FirstCross\n    assert five and factor==0. and n==2560 and int(env.max_episode_length)==375\n    crossing=FirstCross(n,thresholds[0])'),
       ('        obs,_,done,_ = env.step(execute(a,cap))','        crossing.add(a,length==0,t+1)'),
       ('    if observer is not None:\n        d[\'action_tail\']', "    d['first_cross_09']=crossing.record(keep,length)")):
        assert text.count(target)==1
        text=text.replace(target,extra+'\n'+target)
    compile(text,'cap_frozen','exec')
    return text


if __name__=='__main__':
    # Original directory remains on sys.path. No edits to the official evaluator.
    code=instrument(Path(__file__).with_name('evaluate.py'))
    print('CAP_ORIGINAL',EVAL,'CAP_PROBE',sha256(code.encode()).hexdigest(),flush=True)
    exec(compile(code,'cap_frozen','exec'),{'__name__':'__main__','__file__':str(Path(__file__).with_name('evaluate.py'))})
