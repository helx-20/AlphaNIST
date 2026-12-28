"""Form all cross-dataset inner product sums with no matched-seed assumption."""
from hashlib import sha256
from pathlib import Path
import json
import re
import sys
import torch
import numpy as np

FILES=('balanceGram97formal.json','jointGram97formal.json')
BANK=('Group97Formal','Joint97Formal')
FIRST=(974000,980000)
D_TABLE='0a27bc6136f3f12bb8d210e9a23fe91888249f16773c45c5966469c6597695d8'
ACTOR='717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa'
PRIMARY='5436af504533226d35d5d5743ce58f853fee6225d2ef912a9166cc8053422f3b'


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def validate(d,k):
    assert d['part']=='formal' and re.fullmatch(BANK[k]+'[a-z]',d['tag'])
    assert d['actor']==ACTOR and d['methods']==['time','shuffle','balance'] and d['size']==1749136
    assert [v['index'] for v in d['rows']]==list(range(FIRST[k],FIRST[k]+96))
    if k:
        assert d['table']==D_TABLE
    for r in d['rows']:
        assert [c['seed'] for c in r['cards']]==[97000000+20*r['index']+j for j in (0,1)]
        assert len(r['hashes'])==len(r['cards'])==2
        assert 'file' in r['cards'][0] and 'file' not in r['cards'][1]
        assert all((c['table']==D_TABLE)==bool(k) and c['index']==r['index'] for c in r['cards'])


def load_vectors(root,d):
    base=root/'target20'/'search'/d['tag']
    assert digest(Path(d['tag']+'.log'))==d['raw_log']
    assert Path(d['tag']+'.out').read_text().splitlines()[-1]=='DONE'
    buf=torch.empty((len(d['rows']),2,3,d['size']),dtype=torch.float32)
    for val,r in zip(buf,d['rows'],strict=True):
        i=r['index']
        for j,h in enumerate(r['hashes']):
            assert digest(base/f'report-{i}-{j}.json')==h
        p=base/f'vector-{i}.pt'
        assert digest(p)==r['cards'][0]['file']
        z=torch.load(p,map_location='cpu',weights_only=True)
        assert z.shape==(3,2,d['size']) and z.dtype==torch.float32 and torch.isfinite(z).all()
        val.copy_(z.transpose(0,1))
    return buf


def products(x,y,first=None,second=None):
    assert x.ndim==y.ndim==4 and x.shape[1:]==y.shape[1:] and x.shape[1:3]==(2,3)
    sx,sy=[a.sum(0,dtype=torch.float64) for a in (x,y)]
    left=[]
    right=[]
    for data,own,other,rows,target in [(x,sx,sy,first,left),(y,sy,sx,second,right)]:
        assert rows is None or len(rows)==len(data)
        for i,v in enumerate(data):
            u=v.double()
            if rows is not None:
                self_products=u@u.transpose(-2,-1)
                cw=u@own.transpose(-2,-1)-self_products
                np.testing.assert_allclose(self_products.numpy(),rows[i]['self'],rtol=2e-11,atol=1e-12)
                np.testing.assert_allclose(cw.numpy(),rows[i]['other'],rtol=2e-11,atol=1e-12)
            target.append((u@other.transpose(-2,-1)).numpy())
    left=np.asarray(left)
    right=np.asarray(right).swapaxes(-1,-2)
    direct=(sx@sy.transpose(-2,-1)).numpy()
    for block in (left,right):
        assert np.isfinite(block).all()
        np.testing.assert_allclose(block.sum(axis=0),direct,rtol=1e-11,atol=1e-11)
    return dict(left=left.tolist(),right=right.tolist(),total=direct.tolist())


def run(root):
    files=list(map(Path,FILES))
    inputs={p.name:digest(p) for p in files}
    assert inputs[FILES[0]]==PRIMARY
    d=[json.loads(p.read_bytes()) for p in files]
    for k,q in enumerate(d):
        validate(q,k)
    for k in ('actor','network','offset','size'):
        assert d[0][k]==d[1][k]
    for k in ('first_rng','initial','resets','seed'):
        assert len({c[k] for v in d for row in v['rows'] for c in row['cards']})==384
    data=[load_vectors(root,q) for q in d]
    p=products(*data,d[0]['rows'],d[1]['rows'])
    return dict(inputs=inputs,actor=ACTOR,**p)


if __name__=='__main__':
    torch.set_num_threads(3)
    data=run(Path(sys.argv[1]))
    with open(sys.argv[2],'x') as f:
        json.dump(data,f,sort_keys=True,allow_nan=False,separators=(',',':'))
        f.write('\n')
    print(digest(Path(sys.argv[2])))
