"""Check the 0.6-only transformations and the age/device restrictions, before simulation."""
from pathlib import Path
import torch
from road_scale import ARMS,ENDS,CELLS,label,evaluation,stamp,spec,metadata,endpoint,STD,SEEDS,MULT,job
from road_scale_panel import inspect
from road_source import parse
from test_road_panel import reject


def test():
    assert ARMS==('plain','backdeep','stepwise') and ENDS==(104,108,112,116)
    assert len(CELLS)==12 and MULT==.6
    root=Path.cwd()
    for k,m in CELLS.items():
        a=int(m[-3:])
        assert (a-4,m[:-3],a)==parse(label(m))
        assert all(evaluation(k,s)==k for s in SEEDS)
        assert stamp(k)['stage']==m and k=='v117'+m
        assert metadata(k).name=='roadScale117'+m+'.json'
        assert endpoint(root,k)==root/'roadScale117'/k/f'model_{a}000.pt'
        actor={STD:torch.arange(1.,9.),'mean':torch.arange(3.)}
        src={u:t.clone() for u,t in actor.items()}
        result=spec(k,actor,'d'*64)
        assert result['diagnostic']==dict(name=label(m),key=k,source='d'*64,multiplier=MULT)
        y=result['actor_state_dict']
        assert torch.equal(y[STD],actor[STD]*MULT) and torch.equal(y['mean'],actor['mean'])
        assert all(torch.equal(v,src[u]) and y[u].data_ptr()!=v.data_ptr() for u,v in actor.items())
        reject(job,root,'original',k,SEEDS[0],0)
        reject(spec,k,{STD:torch.zeros(8)},'d'*64)
    for m in ('plain100','stepwise1120','backdeep102','deepbag116','plain116.0'):
        reject(label,m)
    for a in ('100','101','115','120'):
        reject(inspect,root,a)
    print('12 scaled endpoints, 60 identifiers, 33 rejected inputs')


if __name__=='__main__':
    test()
