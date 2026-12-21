"""Check the four matched gear conditions and strict contact threshold without a GPU."""
from types import SimpleNamespace as Obj
import torch
from gear_check import check, groups


def test():
    n=64
    cells=torch.tensor([5,5,5,15,15,15,1,17])
    failed=torch.tensor([0]*7+[3]*5+[1,4,6,7])
    flags=torch.zeros(len(failed),6,dtype=torch.bool)
    flags[:,2]=True
    ref=dict(rows=dict(slot=failed,cell=cells[failed],flags=flags,length=torch.ones_like(failed)),
             bank=dict(cells=cells,info=dict(tags=['random','assembled','near','pick'])))
    slots,g,meta=groups(ref,n,556)
    assert [r['slot'] for r in meta]==[0,3] and [r['distinct_peers'] for r in meta]==[2,2]
    assert (slots[g==0]==0).all() and (slots[g==2]==3).all()
    assert (cells[slots[g==1]]==5).all() and (cells[slots[g==3]]==15).all()
    assert not torch.isin(slots[g%2==1],torch.tensor([0,3])).any()
    forces=torch.zeros(n,2,1,3)
    forces[:,0,0,0]=50.
    forces[g==0,1,0,2]=51.
    sensor=Obj(data=Obj(force_matrix_w=Obj(torch=forces)))
    def normal(raw,**kw):
        return forces.norm(dim=-1).flatten(1).amax(1)>kw['threshold']
    cfg=Obj(func=normal,params=dict(sensor_cfg=Obj(name='assembly_contact'),threshold=50.))
    raw=Obj(termination_manager=Obj(get_term_cfg=lambda _:cfg),scene=Obj(sensors={'assembly_contact':sensor}),
            episode_length_buf=torch.zeros(n))
    def sampler(*,state_ids):
        acc.sampled_slots.copy_(state_ids)
    acc=Obj(sampled_slots=torch.full((n,),-1),_sampler=Obj(reset=sampler))
    def reset():
        acc._sampler.reset()
        return {'policy':acc.sampled_slots[:,None]},{}
    env=Obj(reset=reset,num_envs=n,device='cpu')
    zero=torch.zeros(n)
    clone=Obj(env=env,raw=raw,acc=acc,restore=lambda _:None,lanes=torch.arange(n),
              mu=zero,orig_mu=zero,friction=zero,orig_friction=zero)
    actions=[]
    def actor(obs,**kw):
        return torch.randn(n,8)
    def step(env,a):
        x=torch.zeros(n,6,dtype=torch.bool)
        x[:,2]=cfg.func(raw,**cfg.params)
        actions.append(a)
        return {},x.any(1),x
    result=check(clone,actor,ref,step,556)
    assert cfg.func is normal and acc._sampler.reset is sampler
    assert torch.equal(actions[0][:,7],actions[1][:,7])
    assert all((a[:,:7]==0).all() for a in actions[1:])
    assert not actions[2].any() and (actions[3][:,7]==-1).all()
    for rows in result['conditions'].values():
        assert [r['flag_counts'][2] for r in rows]==[16,0,0,0]
        assert [r['force_p10_p50_p90_N'][1] for r in rows]==[51.,50.,50.,50.]


if __name__=='__main__':
    test()
    print('PASS')
