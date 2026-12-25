"""Two CPU ranks, real archived observations, optimizer and network, synthetic training rows."""
from pathlib import Path
import copy,sys
import torch
import torch.distributed as dist
from ppo_path import inputs,BASE,verified,load,build,collect,together
from shuffle_replay import replay,snapshot,equal,params,perm_seed,update_once


def test(root):
    rank=dist.get_rank()
    assert dist.get_world_size()==2
    torch.set_num_threads(2)
    torch.manual_seed(9243+rank)
    obs,_,_=inputs(root,BASE)
    model=verified(Path('ExtendOrdinaryS68U5000.log'),55000,offset=1000)
    n=24
    alg=build(obs,load(model),n,rank,False)
    alg.entropy_coef=.006
    assert alg.actor.training and alg.critic.training
    common=together(alg)
    g=torch.Generator().manual_seed(871+rank)
    ix=torch.randint(len(obs),(33,n),generator=g)
    choice=torch.randint(45,(32,n),generator=g)
    collect(alg,obs,ix,(choice==1).float(),choice<4,choice==2)
    mass=torch.rand((32,n),generator=g)+.6
    mass[:,::7]*=.5
    start=copy.deepcopy(snapshot(alg))
    rng=torch.get_rng_state()
    values,rec=replay(alg,mass,14910,rank,True)
    equal(snapshot(alg),start)
    assert common==together(alg) and rec['repeat']['identical'] and rec['repeat']['peak']==0.
    assert torch.equal(torch.get_rng_state(),rng) and not torch.equal(*values)
    r=params(alg.actor)
    rep=update_once(alg,mass,perm_seed(14910,rank,1),mass.device)
    assert torch.equal(params(alg.actor)-r,values[1]) and rep==rec['records'][1]
    together(alg)
    if not rank:
        print('SHUFFLE_UPDATE_OK')


if __name__=='__main__':
    dist.init_process_group('gloo')
    try:
        test(Path(sys.argv[1]))
    finally:
        dist.destroy_process_group()
