"""Run all three raw-collection modes against a CPU-only outcome stream."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
import torch
from frozen_harvest import compare
from harvest_report import run


def test(folder):
    n=2560
    ids=torch.arange(n)
    cells=ids%5
    z=torch.zeros(n)
    monitor=Obj(success_size=z.clone(),success_rate=z.clone(),success_pointer=z.clone(),_outcome_buf=z.clone())
    def assign(state_ids=ids):
        acc.sampled_slots.copy_(state_ids)
        acc.sampled_cells.copy_(cells[state_ids])
    sampler=Obj(reset=assign,reseed=lambda seed:None,episode_counts=Obj(torch=z.clone()))
    acc=Obj(_sampler=sampler,success_monitor=monitor,monitor_success_rate=monitor.success_rate,
            sampled_slots=ids.clone(),state_cell_indices=cells,sampled_cells=cells.clone(),state_tag_names=['test'])
    age=torch.zeros_like(ids)
    obs={'perception':torch.zeros(1).expand(n,2304),'policy':torch.zeros(n,1)}
    def reset():
        sampler.reset()
        age.zero_()
        obs['policy'].zero_()
        return obs,{}
    def copy(s,d,o):
        age[d]=age[s]
        acc.sampled_slots[d]=acc.sampled_slots[s]
        acc.sampled_cells[d]=acc.sampled_cells[s]
        o['policy'][d]=o['policy'][s]
    env=Obj(num_envs=n,device='cpu',reset=reset)
    clone=Obj(env=env,lanes=ids,acc=acc,raw=Obj(episode_length_buf=age),
              orig_mu=z,mu=z,orig_friction=z,friction=z,restore=lambda _:None,copy=copy)
    def actor(obs,**kw):
        return torch.rand(n,2)
    def net(x):
        return torch.cat((z[:,None],x[:,:1]),1)
    def step(env,a):
        age.add_(1)
        done=(a[:,0]<.024)|(age>=350)
        fail=done & (a[:,1]<.1)
        flags=torch.zeros((n,6),dtype=torch.bool)
        flags[:,2]=fail
        flags[:,4]=done & ~fail
        age[done]=0
        acc.sampled_slots[done]=ids[done]
        acc.sampled_cells[done]=cells[done]
        obs['policy'][:,0].copy_(a[:,1])
        return obs,done,flags
    cfg=dict(n=n,seed=511500,tasks=list('abcde'),factor=0,horizon=350,
             matching_material_rows=501,reference_rows=501,reference_panel='test')
    for _ in range(2):
        compare(clone,actor,net,step,lambda:None,folder,'test',cfg)
        d=run(folder)
        assert all(q['same_first_32_terminals'] for q in d['arms'].values())
        assert d['arms']['tree']['repeat_events']>0
        assert d['arms']['split']['copies']>0
        assert d['arms']['control']['last640']['overall']['steps']==n*640
        assert d['arms']['control']['all']['overall']['failed']==d['arms']['control']['all']['overall']['failed_roots']


if __name__=='__main__':
    torch.set_num_threads(1)
    with TemporaryDirectory() as d:
        test(Path(d))
    print('PASS')
