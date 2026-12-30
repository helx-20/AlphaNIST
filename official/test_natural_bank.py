"""Only replace the training reset table between precollection and sampler construction."""
from pathlib import Path
from types import SimpleNamespace as Bag
import sys
import torch
from natural_replay import WIDTH,install


class Reset:
    def _precollect(self,env,cfg):
        assert env.num_envs==WIDTH
        self.precollecting_phase=False
        self._num_cells=35
        self.state_data=torch.zeros(8192,72)
        self._sampler=None
        self.success_monitor=None
        if cfg=='late':
            self._sampler=object()


def test(path):
    torch.set_num_threads(2)
    env=Bag(device='cpu',num_envs=WIDTH)
    cfg=Bag(scene=env,events=Bag(reset_strategies=Bag(func=Reset)))
    source=torch.load(path,weights_only=True,map_location='cpu')
    pre=Reset._precollect
    install(cfg,torch,path)
    acc=Reset()
    acc._precollect(env,None)
    assert pre is Reset._precollect and acc._state_target_size==262144
    assert torch.equal(acc.state_data,source['state'])
    assert torch.equal(acc.state_cell_indices,source['cells'])
    assert not hasattr(acc,'materials')
    install(cfg,torch,path)
    try:
        Reset()._precollect(env,'late')
    except AssertionError:
        pass
    else:
        raise AssertionError('after the sampler was built')
    finally:
        Reset._precollect=pre
    print('Training bank of 262144 slots and sampler timing OK')


if __name__=='__main__':
    test(Path(sys.argv[1])/'target20'/'pool62'/'shared.pt')
