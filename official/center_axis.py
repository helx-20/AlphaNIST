"""Read signed standard deviations in the four fresh matched arms; verify full actor inner products."""
from pathlib import Path
import sys,json,io
import numpy as np
from signed_scale import digest,inception


def run(root,jobs,pin):
    import torch
    raw=Path('centerGram118formal.json').read_bytes()
    assert digest(raw)==pin
    gram=json.loads(raw)
    assert gram['part']=='formal' and gram['tag'].startswith('Cent118Formal')
    assert gram['methods']==list('PRWM') and gram['labels']==['sweep','first','update']
    ckpt,=(jobs/'SearchGrowplainS78U4000/logs/rsl_rl/nist').glob('*/model_84000.pt')
    init=inception(ckpt)
    off=init['offset']
    assert gram['offset']==off==622976 and gram['actor']==init['model']
    assert len(gram['rows'])==len(set(v['vector'] for v in gram['rows']))==96
    out=[]
    for i,r in enumerate(gram['rows'],1188000):
        v=(root/'target20/search'/gram['tag']/f'vector-{i}.pt').read_bytes()
        assert r['index']==i and digest(v)==r['vector']
        x=torch.load(io.BytesIO(v),map_location='cpu',weights_only=True)
        assert x.dtype==torch.float64 and x.shape==(3,4,1749136)
        eye=(x@x.transpose(-2,-1)).numpy()
        np.testing.assert_allclose(eye,r['self'],atol=1.e-9,rtol=1.e-11)
        out.append(dict(index=i,vector=r['vector'],raw=x[...,off:off+8].tolist()))
        del x,v
    return dict(rows=out,gram=pin,methods=gram['methods'],init=init,program=digest(Path(__file__).read_bytes()))


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]),allow_nan=False,sort_keys=True))
