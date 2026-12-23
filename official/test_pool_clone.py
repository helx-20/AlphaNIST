"""CPU counterexamples for physical identity and stale state in a mixed-task transfer."""
from types import SimpleNamespace as NS

import torch

from pool_clone import MixedClone,rows_by_world,lanes


def refuse(fn):
    try:
        fn()
    except (AssertionError,RuntimeError):
        return
    raise AssertionError('bad copy accepted')


def run():
    assert rows_by_world(torch.tensor([-1,0,0,1,1,-1]),2)==slice(1,5)
    refuse(lambda:rows_by_world(torch.tensor([0,1,0,1]),2))
    refuse(lambda:rows_by_world(torch.tensor([0,-1,1]),2))
    obj=MixedClone.__new__(MixedClone)
    n=7
    s=torch.tensor([0,0,0,1])
    d=torch.tensor([3,4,5,6])
    def ints():
        return torch.arange(n)
    def tensor(k):
        return torch.randn(n,k,generator=torch.Generator().manual_seed(k))
    def hist(dim):
        shape=(n,3,4) if dim is not None else (3,n,4)
        return NS(_num_pushes=ints(),_buffer=torch.arange(n*12).view(shape),_stack_dim_internal=dim)
    obj.raw=NS(episode_length_buf=ints()+3,
               action_manager=NS(action=tensor(8),prev_action=tensor(8)+10.),
               observation_manager=NS(_group_obs_term_history_buffer={'policy':{'old':hist(None),'new':hist(1)}}))
    slots=ints()
    slots[0]=262143
    cells=torch.arange(262144)%35
    obj.acc=NS(sampled_slots=slots,sampled_cells=cells[slots],state_cell_indices=cells,
               _sampler=NS(indices=NS(torch=slots.int()),state_ids=NS(torch=slots.clone())))
    obj.ids=torch.tensor([2,6,7,9,18])
    mesh=obj.ids[obj.acc.sampled_cells%5]
    obj.var=NS(variant_ids=mesh,held_asset=NS(mesh_variant_ids=NS(torch=mesh.clone())))
    obs={'policy':tensor(150),'perception':tensor(2304)}
    obj.model={'shape_source_ptr':torch.arange(n*14).reshape(n,14),'body_inertia':tensor(24),
               'solver_geom_quat':tensor(56),'solver_body_iquat':tensor(64)}
    obj.warm=tensor(12)
    all_rows=(*lanes(obj.raw,obj.acc),mesh,obj.var.held_asset.mesh_variant_ids.torch,
              *obj.model.values(),obj.warm,*obs.values())
    for v in all_rows:
        v[d]=v[s]
    verify=lambda:obj.verify(s,d,obs)
    verify()
    for v in all_rows:
        v[d[0]]-=1
        refuse(verify)
        v[d[0]]=v[s[0]]
        verify()
    print('OK',len(all_rows),'independent stale-field counterexamples')


if __name__=='__main__':
    run()
