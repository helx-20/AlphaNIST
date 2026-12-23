"""Assert exact CPU parameter, data and RNG equivalence with the PPO minibatch observer active."""
from pathlib import Path
import json
import sys

import torch
import torch.distributed as dist

from kl_trace import Observer,measured
from ppo_path import exercise
from state_risk import digest


def probe(root,at,n,k):
    hook=Observer()
    with hook.observe():
        result=exercise(root,at,n,k)
    v=hook.data()
    assert len(v)==k*20
    merged=[torch.empty_like(v) for _ in range(2)]
    dist.all_gather(merged,v)
    d=measured(torch.stack(merged))
    assert (d['n']==n*32//4).all()
    assert d['after'][0].tolist()==[x for point in result['updates'] for x in point['lr']]
    assert d['before'][0,0]>0
    return result


if __name__=='__main__':
    root,at,n,k,out=sys.argv[1:]
    dist.init_process_group('gloo')
    try:
        d=probe(Path(root),int(at),int(n),int(k))
        if dist.get_rank()==0:
            with Path(out).open('x') as f:
                json.dump(d,f,indent=2,allow_nan=False)
                f.write('\n')
            print('OBSERVER_MATCH',at,n,k,digest(Path(out)))
        dist.barrier()
    finally:
        dist.destroy_process_group()
