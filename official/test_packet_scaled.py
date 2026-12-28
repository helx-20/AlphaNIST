"""Exercise interaction signs, shared paired draws and the enlarged interval family."""
import numpy as np
import torch
from packet_scaled_stats import compare,comparisons,START,CELLS
from packet_scale import original,stamp,spec,STD


def main():
    rng=np.random.default_rng(2026097)
    slots=rng.integers(0,23,size=(5,5,90))
    for mode,size in (('base',12),('all',42)):
        codes,pairs=comparisons(mode)
        keys=[START,*list(CELLS)[:len(codes)-1]]
        rownames=['start',*codes[1:]]
        base={k:{'clean':rng.random(slots.shape)<.85} for k in rownames}
        data={k:{'clean':rng.random(slots.shape)<.9} for k in keys}
        s=compare(mode,data,base,slots,200)
        assert s['family']==size and s['critical']>0
        for left,right in pairs:
            a,b=codes.index(left),codes.index(right)
            d=lambda tab,ls:100*(tab[ls[a]]['clean'].mean()-tab[ls[b]]['clean'].mean())
            t=left+'_'+right
            assert np.isclose(s['items'][t]['pp'],d(data,keys))
            assert np.isclose(s['items']['change_'+t]['pp'],d(data,keys)-d(base,rownames))
        for k,t in zip(keys,rownames,strict=True):
            data[k]=base[t]
        z=compare(mode,data,base,slots,200)
        assert all(v['pp']==0 and v['se']==0 and v['joint'] is None
                   for k,v in z['items'].items() if k.startswith('change_'))
    for k,m in CELLS.items():
        assert stamp(k)['stage']==m
        actor={STD:torch.arange(1.,9.),'mean':torch.tensor([.9])}
        y=spec(k,actor,'abc')
        assert torch.equal(y['actor_state_dict'][STD],actor[STD]*.6)
        assert torch.equal(y['actor_state_dict']['mean'],actor['mean'])
        assert torch.equal(actor[STD],torch.arange(1.,9.))
        assert original.parse(y['diagnostic']['name'])==(84,m,86)
    print('6 models, paired 12/42 and identical-scale counterexample ok')


if __name__=='__main__':
    main()
