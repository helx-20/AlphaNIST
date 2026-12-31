"""First from-start visit by rank, retaining slots across the three later training windows."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from peak_visits import AUDIT,PARENT,BANK,K,H,WIDTH,digest,rank

READER="7995d826fba46bf88a3cf15af03a09985ed5e6fa28408fda73e8d0e8388cbe38"
PINS={88:AUDIT,
      90:"4f2ba18f7afd0e564e00283b7e1e15b0ca3288e6a2c658ed595fbffb8ff522e1",
      92:"433aeb84e4c85461406d2612bf86a7002f280d4a94febea788dfacee4e0375be",
      94:"18a613e88ef30c10cf5428cf4e5bef66ea2a70a78e5c683530a87e1b9918daeb"}


def chain(folder):
    prev=PARENT
    parts=[]
    for s,h in PINS.items():
        stem=f'StepwiseGrowplainS{s}U4000'
        f=folder/(stem+'.json')
        assert digest(f)==h
        meta=json.loads(f.read_bytes())
        assert meta['stem']==stem and meta['parent']==prev==meta['start']
        assert meta['age']==(104+2*(s-88))*1000 and meta['ticks']==H
        assert meta['bank']==BANK and meta['updates']==meta['entropy_on']==4000
        assert meta['method']=='growplain' and meta['arm']=='control'
        assert meta['solver_faults']==0 and meta['total']['steps']==2*WIDTH*H
        assert [r['seed'] for r in meta['ranks']]==[s,s+1]
        prev=meta['model']['sha']
        if s!=88:
            parts.append(meta)
    return parts


def collect_more(root,folder):
    cell=None
    spans=[]
    meta=chain(folder)
    for d in meta:
        pair=[]
        for r in d['ranks']:
            cells,tick,code,length=rank(root/'target20'/'search'/d['stem'],r,r['seed'])
            if cell is None:
                cell=cells
            assert np.array_equal(cell,cells)
            assert (code>=0).sum()>0 and np.array_equal(code>=0,length>0)
            pair.append([tick,code,length])
        spans.append(pair)
    assert len(cell)==K
    return dict(cells=cell,ages=np.array([v['age'] for v in meta]),sources=np.array(list(PINS.values())),
                **{k:np.stack([[p[i] for p in q] for q in spans]) for i,k in enumerate(['tick','code','length'])})


if __name__=='__main__':
    torch.set_num_threads(1)
    dest=Path(sys.argv[2])
    if Path(__file__).is_file():
        assert digest(Path(__file__).with_name('peak_visits.py'))==READER
    assert dest.name=='visits105later.npz'
    a=collect_more(Path(sys.argv[1]),Path.cwd())
    if dest.exists():
        with np.load(dest,allow_pickle=False) as f:
            assert set(f.files)==set(a) and all(np.array_equal(f[k],x) for k,x in a.items())
    else:
        with dest.open('xb') as f:
            np.savez_compressed(f,**a)
    print(digest(dest))
