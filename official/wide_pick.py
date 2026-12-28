"""Create V from 76-84k training histories and an auditable integer allocation."""
import hashlib,json,sys
from pathlib import Path
import torch
import numpy as np
from minmax_windows import experiment
from dense_exposure import digest,PARENT,BANK,HISTORY
from dense_bag import signature,probability
from early_visit import COPY_SHA,CELL_SHA

CERT='faea78c5840e7c09e533a293538b214ee161f00f01fea44708a48ef8d6a76760'
WIDE='091c16e6e16d21cdc12fdf5b28eb7b4210f3ee0055c868bba0ab179191338abe'
OLD='66af579331fe58d313fe3f46359b2b975b609f6a898fabc1222b4dde7ee259e4'


def fingerprint(seq):
    h=hashlib.sha256()
    for v in seq:
        h.update(v.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def build(root):
    origin=Path('reachgrowplain84.json')
    path=Path('dense97mildbag.json')
    cert=Path('minmaxFit97.json')
    assert digest(origin)==HISTORY[84] and digest(path)==OLD and digest(cert)==CERT
    prev=json.loads(path.read_bytes())
    stage=json.loads(origin.read_bytes())
    task,h,m,y,info=experiment(root,json.loads(cert.read_bytes()))
    assert signature(m)==COPY_SHA==prev['array'] and np.array_equal(m,prev['copies'])
    assert signature(y)==WIDE==info['copies']
    assert prev['actor']==stage['actor']==PARENT and prev['bank']==stage['bank']==BANK
    assert prev['cells']==CELL_SHA and prev['extra']==1 and prev['tag']=='mildbag'
    assert prev['origin_table']==stage['table']
    file=root/stage['job']/'risk-128000.pt'
    assert digest(file)==stage['risk']
    risk=torch.load(file,weights_only=True,map_location='cpu')['scores']
    assert fingerprint([risk])==stage['scores']==prev['scores']
    def signs(v):
        p,q=[torch.from_numpy(t) for t in probability(task,risk.numpy(),v)]
        assert float((p/q).max())*4/3<2.8
        return fingerprint([p,q]),fingerprint([(p/q).float()])
    assert signs(m)==(prev['table'],prev['ratio'])
    table,ratio=signs(y)
    assert table!=prev['table'] and ratio!=prev['ratio']
    assert y.sum()==m.sum()==524288 and np.all(y>=1)
    for t in range(5):
        keep=task==t
        assert y[keep].sum()==m[keep].sum()==2*keep.sum()
    return dict(prev,tag='widebag',array=WIDE,copies=y.tolist(),
                table=table,ratio=ratio,certificate=CERT)


if __name__=='__main__':
    torch.set_num_threads(2)
    d=build(Path(sys.argv[1])/'target20'/'search')
    print(json.dumps(d,allow_nan=False,separators=(',',':'),sort_keys=True))
