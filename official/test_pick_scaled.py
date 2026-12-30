from pathlib import Path
import torch
import pick_scaled as x


def reject(f,*args):
    try:
        f(*args)
    except (AssertionError,KeyError,ValueError):
        return
    raise AssertionError(args)


def test():
    seen=set()
    for m in x.ARMS:
        for a in x.ENDS:
            stage=m+str(a)
            k=x.key(stage)
            name,lib=x.native(stage)
            assert k not in seen and x.label(stage)==name
            assert [lib.device(name,s) for s in x.SEEDS]==x.CARDS
            seen.add(k)
            if stage in x.OLD:
                reject(x.endpoint,Path('/x'),k)
                continue
            pin=x.stamp(k)
            assert pin['stage']==stage and pin['seeds']==list(x.SEEDS)
            assert x.endpoint(Path('/x'),k)==Path('/x')/'pickScaled118'/k/f'model_{a}000.pt'
            actor={x.STD:torch.arange(1.,9.),'z':torch.arange(16.).reshape(8,2)}
            out=x.spec(k,actor,'z'*64)
            for j,t in actor.items():
                v=out['actor_state_dict'][j]
                assert torch.equal(v,t*.6 if j==x.STD else t) and t.data_ptr()!=v.data_ptr()
            assert out['diagnostic']==dict(key=k,name=name,source='z'*64,multiplier=.6)
            for bad in (torch.ones(9),torch.full((8,),float('nan')),torch.zeros(8),-actor[x.STD]):
                reject(x.spec,k,{x.STD:bad},'z'*64)
            for s,g in zip(x.SEEDS,x.CARDS):
                reject(x.job,Path('/x'),'original',k,s,1-g)
                reject(x.job,Path('/x'),'other',k,s,g)
    assert len(seen)==12
    for j in ('w86','X90','W87','R87','A92','P85','Z90','W086'):
        reject(x.key,j)
        reject(x.native,j)
    print('12 sources, 8 scaling rules, 132 negative checks')


if __name__=='__main__':
    test()
