"""Replay consistency checks with fixed fake catalogs and altered lengths."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import torch

from warm_replay import BASE,FLAGS,digest,pack
from warm_data import data,validate
from target_reset import TestStarts


def test():
    with TemporaryDirectory() as home:
        root=Path(home)
        f=root/'target20/valueReplay/smoke-66'
        f.mkdir(parents=True)
        path=root/'example.pt'
        path.write_bytes(b'smoke catalog')
        cells=torch.arange(8192)%35
        bank=dict(material='test',cells=cells)
        seed=730066
        sampler=TestStarts(cells,seed+27000)
        tickets=torch.arange(4096)
        slots=sampler.draw(4096)
        zero=tickets*0
        age=[zero,torch.ones_like(zero)]
        flags=torch.zeros(4096,6,dtype=torch.bool)
        flags[::2,1]=True
        flags[1::2,4]=True
        x=torch.randn(2,4096,278)
        m=dict(rank=66,source=BASE,catalog=digest(path),k=4096,lanes=4096,seed=seed,
               ticks=2,horizon=350,cap=0.,signature='a'*64,flags=list(FLAGS),material='test',
               sampler=sampler.audit(),solver=0,actor_frozen=True)
        pack(f,([tickets,tickets],age,[slots,slots],[torch.zeros_like(flags),flags]),x,4096,cells,m)
        with patch('warm_data.banks',return_value={66:bank}),patch('warm_data.catalog',return_value=path):
            sample=data(root,(66,),mode='smoke')
            assert sample.prior()==.5 and torch.equal(sample.x,x.transpose(0,1).reshape(-1,278))
            assert torch.equal(sample.task,cells[slots]%5)
            assert torch.equal(sample.age,torch.arange(8192)%2)
            assert sample.target[:4].tolist()==[-1,-1,0,0]
            (f/'x-000000.pt').write_bytes(b'bad data')
            try:
                data(root,(66,),mode='smoke')
            except AssertionError:
                pass
            else:
                raise AssertionError('mismatched feature file accepted')
        index=torch.load(f/'index.pt',weights_only=True)
        index['rows']['first'][0]=1
        try:
            validate(index,66,bank,path,'smoke')
        except AssertionError:
            pass
        else:
            raise AssertionError('bad age accepted')
    print('WARM_DATA_OK')


if __name__=='__main__':
    test()
