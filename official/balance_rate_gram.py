"""Descriptive rate normalization using existing 20-step replays, no actor updates."""
from hashlib import sha256
from pathlib import Path
import json,sys
import numpy as np
import torch

SOURCE='c5943763b2995133621c68bc0effb02dba5cec7ce5d2ac8a52b03d371c73e8e9'
SCHEMES=['time','shuffle','balance']


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def exposure(source,folder,row):
    totals=[]
    for rank in range(2):
        p=folder/f"report-{row['index']}-{rank}.json"
        assert digest(p)==row['hashes'][rank]
        r=json.loads(p.read_bytes())
        m=r['measure']
        assert r['part']=='formal' and r['actor']==source['actor'] and r['network']==source['network']
        assert m['index']==row['index'] and m['rank']==rank and m['lr']==row['lr']
        a=np.array([[[draw['rates'] for draw in group['records']] for group in m['groups'][s]]
                    for s in SCHEMES])
        assert a.shape==(3,4,2,20) and np.all((a>1e-6)&(a<.011))
        np.testing.assert_allclose(a.mean((1,2)),row['rates'],rtol=1e-14)
        totals.append(a.sum(3))
    np.testing.assert_array_equal(totals[0],totals[1])
    return totals[0]


def vector(folder,row):
    f=folder/f"vector-{row['index']}.pt"
    assert digest(f)==row['vector']
    v=torch.load(f,map_location='cpu',weights_only=True)
    assert v.shape==(3,1749136) and v.dtype==torch.double and torch.isfinite(v).all()
    np.testing.assert_allclose((v@v.T).numpy(),row['self'],rtol=1e-10,atol=1e-15)
    return v


def read(root,folder):
    file=root/'updateGram97formal.json'
    assert digest(file)==SOURCE
    s=json.loads(file.read_bytes())
    rows=s['rows']
    assert s['tag']==folder.name=='Delta97Formala' and s['methods']==SCHEMES
    assert [r['index'] for r in rows]==list(range(976000,976096))
    assert len({v['lr'] for v in rows})==1
    ref=20*rows[0]['lr']
    total=torch.zeros((3,1749136),dtype=torch.double)
    pooled=torch.zeros_like(total)
    data=[]
    for r in rows:
        rates=exposure(s,folder,r)
        factor=ref/rates.mean((1,2))
        v=vector(folder,r)
        total+=v
        pooled+=torch.from_numpy(factor[:,None])*v
        data.append(dict(index=r['index'],rates=rates.tolist(),factor=factor.tolist()))
    for r,d in zip(rows,data,strict=True):
        v=vector(folder,r)
        np.testing.assert_allclose((v@(total-v).T).numpy(),r['other'],rtol=1e-10,atol=1e-15)
        m=v*torch.tensor(d['factor'],dtype=torch.double)[:,None]
        d['other']=(m@(pooled-m).T).tolist()
    return dict(reference=ref,source=SOURCE,rows=data)


if __name__=='__main__':
    torch.set_num_threads(2)
    work,path,out=map(Path,sys.argv[1:])
    data=read(work,path)
    with out.open('x') as f:
        json.dump(data,f,sort_keys=True,separators=(',',':'),allow_nan=False)
        f.write('\n')
    print(len(data['rows']),digest(out))
