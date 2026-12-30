"""Use single-axis basis values to exercise all registered donor masks."""
from itertools import product
from pick_noise_source import STAGES,CELLS,metadata,spec,naming,STD,torch,identical
import copy
from noise_cross import validate


def test():
    assert set(STAGES)=={'n85','j85','n86','j86'}
    for a in (85,86):
        cells={k[:3] for k in CELLS.values() if k[3]==a}
        assert cells==set(product('pw',repeat=3))-{tuple('ppp'),tuple('www')}|{tuple('rww'),tuple('wrr')}
    actors={t:{STD:torch.arange(8,dtype=torch.float32)+10*(i+1),'actor':torch.tensor([i])}
            for i,t in enumerate('pwr')}
    keys={k:k*64 for k in actors}
    bad=0
    for key,(i,j,h,a) in CELLS.items():
        x=spec(key,actors,keys)
        z=x['actor_state_dict']
        assert identical(z['actor'],actors[i]['actor'])
        assert x['diagnostic']['labels']==[naming(s,a) for s in key[2:5]]
        for l in range(8):
            assert z[STD][l]==actors[j if l==3 else h][STD][l]
            y=copy.deepcopy(x)
            y['actor_state_dict'][STD][l]+=1
            try:
                validate(y,x)
            except AssertionError:
                bad+=1
            else:
                raise AssertionError('mutated scale')
    assert bad==128
    print('16 hybrids, 128 wrong standard deviations rejected')


if __name__=='__main__':
    test()
