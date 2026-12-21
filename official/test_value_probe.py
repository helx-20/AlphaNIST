"""CPU probe preserves observations, lane order, random streams and first episodes."""
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from tensordict import TensorDict
from value_probe import AGES, ValueProbe


@torch.inference_mode()
def run():
    from isaaclab_tasks.contrib.nist.config.agents.models import SimBaModel
    torch.set_num_threads(2)
    torch.manual_seed(772)
    length=torch.tensor([375,1,32,33,64,65,128,129,256,257,320,321,375])
    keep=torch.tensor([7,2,0,5,4,8,1,11,10,9,3,6])
    n=len(length)
    obs=TensorDict(dict(policy=torch.randn(n,150),perception=torch.randn(n,2304)),batch_size=[n])
    enc=dict(perception=dict(class_name='isaaclab_tasks.contrib.nist.config.agents.models:MLPEncoder',
                             output_dim=128,hidden_dims=[256],activation='elu',last_activation='elu'))
    model=SimBaModel(obs[:2],dict(critic=['policy','perception']),'critic',1,
                     activation='swish',obs_normalization=True,encoder_cfg=enc).eval()
    params=dict(critic_state_dict=model.state_dict())
    with TemporaryDirectory() as folder:
        path=Path(folder)/'test_model.pt'
        torch.save(params,path)
        for lanes in (keep,keep[length[keep]<=64]):
            rng=torch.random.get_rng_state()
            probe=ValueProbe()
            want={}
            for age in (*AGES,321):
                before=obs.clone()
                probe.record(age,obs,length*(length<=age))
                assert all(torch.equal(before[k],obs[k]) for k in before.keys())
                if age in AGES:
                    want[str(age)]=model(obs)[:,0][lanes[length[lanes]>age]]
                obs['policy'].add_(.5)
                obs['perception'].sub_(.1)
            out=probe.finish(path,lanes,length)
            assert out.keys()==want.keys()
            for k,t in want.items():
                torch.testing.assert_close(torch.tensor(out[k]),t,rtol=1e-5,atol=2e-6)
            assert torch.equal(rng,torch.random.get_rng_state())
    print('VALUE_PROBE_OK')


if __name__=='__main__':
    run()
