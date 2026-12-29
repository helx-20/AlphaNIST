"""Construct the single-band training table only from the 76k to 84k training trajectories."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from force_pick import digest,collect,allocation,labels,signature,probability,fingerprint,OLD,HISTORY,BANK,PARENT

EXPECTED='7ba04c1e274480ece2ae31706d8f6907a64652a45a47e92f85e44f85c5da3b69'
LAW='27ec1ff85a37d49ee125677998b609387ea564a3abefa59d38c198b4bb112539'
REASSIGNED=22528


def build(root):
    assert digest(Path('dense97mildbag.json'))==OLD
    design=Path(__file__).with_name('TOUCH_DATA_CN.md')
    prev=json.loads(Path('dense97mildbag.json').read_bytes())
    a,s,x=collect(root,80)
    b,t,y=collect(root,84)
    assert a['actor']==b['previous'] and np.array_equal(s,t)
    assert b['actor']==prev['actor']==PARENT and b['bank']==prev['bank']==BANK
    h=x+y
    task=t%5
    kinds=labels(h)
    assert list(kinds.sum(0))==[38519,75351,406415,413762,45568]
    m=allocation(task,h,[1]*5)
    assert np.array_equal(m,prev['copies'])
    z=allocation(task,h,[1,3,1,1,1])
    assert z.min()>=1 and z.sum()==524288 and signature(z)==EXPECTED
    np.testing.assert_array_equal(np.bincount(task,z),2*np.bincount(task))
    # Independently reconstruct integer numerators from the total and two cumulative counts.
    np.testing.assert_array_equal(kinds@[1,3,1,1,1],h[:,2]+2*(h[:,6]-h[:,5]))
    assert np.abs(z-m).sum()==2*REASSIGNED
    f=root/b['job']/'risk-128000.pt'
    assert digest(f)==b['risk']
    risk=torch.load(f,map_location='cpu',weights_only=True)['scores']
    assert fingerprint([risk])==b['scores']==prev['scores']
    p,q=[torch.from_numpy(w) for w in probability(task,risk.numpy(),z)]
    assert fingerprint([p,q])==LAW and float((p/q).max())*4/3<2.8
    return dict(prev,tag='touchbag',copies=z.tolist(),array=EXPECTED,table=LAW,
                ratio=fingerprint([(p/q).float()]),certificate=digest(design))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(build(Path(sys.argv[1])/'target20'/'search'),separators=(',',':'),allow_nan=False,sort_keys=True))
