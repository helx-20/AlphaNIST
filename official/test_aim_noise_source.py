"""A cloned actor can differ from the verified source in exactly the eight learned scales."""
from pathlib import Path
import torch
from aim_noise_source import CELLS,STAGES,CARDS,SEEDS,naming,spec,STD,identical,validate,metadata


def reject(f):
    try:
        f()
    except AssertionError:
        return
    raise AssertionError('incorrect swap accepted')


def main():
    hashes={t:t*64 for t in 'peijsz'}
    states={t:{STD:torch.arange(8).float()+j+1.,'mean':torch.ones(3,2)*j,'scalar':torch.tensor(j)}
            for j,t in enumerate(hashes)}
    assert len(CELLS)==20 and len({metadata(k) for k in STAGES})==10
    for key,(l,r,a) in CELLS.items():
        assert key=='m93'+l+r+str(a)
        for m in (l,r):
            src,n=naming(m,a)
            assert [src.device(n,b) for b in SEEDS]==CARDS
        y=spec(key,states,hashes)
        raw=spec(key,states,hashes)
        validate(raw,y)
        for k,v in y['actor_state_dict'].items():
            ref=states[r if k==STD else l][k]
            assert identical(v,ref) and v.data_ptr()!=ref.data_ptr()
            raw['actor_state_dict'][k].reshape(-1)[-1]+=1
            reject(lambda:validate(raw,y))
            raw=spec(key,states,hashes)
        raw['diagnostic']['source']=hashes[r]
        reject(lambda:validate(raw,y))
    reject(lambda:naming('s',80))
    reject(lambda:spec('m93jp74',states,dict(hashes,p=hashes['j'])))
    states['p'][STD][3]=float('nan')
    reject(lambda:spec('m93jp74',states,hashes))
    print('OK 20 scale-only swaps, card mapping, device, mutated inputs')


if __name__=='__main__':
    main()
