from pathlib import Path
import json
from tempfile import TemporaryDirectory
import torch
from cause_risk import labels,FLAGS,relabel,diagnose
from state_risk import Risk


def test():
    flags=torch.tensor([[0,0,0,1,0],[0,1,0,1,1],[1,0,0,0,0],[0,0,1,0,0],
                        [0,0,0,0,1],[0,0,0,1,1]],dtype=torch.bool)
    length=torch.tensor([3,375,1,7,375,375])
    y=torch.tensor([0,1,1,1,2,0])
    assert torch.equal(labels(flags,length),y)
    for corrupt in (False,True):
        x=flags.clone()
        t=length.clone()
        if corrupt:
            t[4]=374
        else:
            x[4,4]=False
        try:
            labels(x,t)
        except AssertionError:
            pass
        else:
            raise AssertionError('Unresolved timeout accepted')
    with TemporaryDirectory() as path:
        f=Path(path)
        row=dict(flags=FLAGS,length=length.tolist(),outcome=flags.int().tolist(),factor=.9,excluded=0)
        (f/'index.json').write_text(json.dumps(dict(horizon_steps=375,trials=[row])))
        v=y.repeat_interleave(length)
        binary=(v>0).long()
        d=relabel([f],binary)
        assert d==dict(episodes=[2,3,1],steps=[378,383,375])
        assert torch.equal(v,binary)
    x=torch.randn(len(v),294)
    assert Risk()(x).shape==(len(v),2)
    net=Risk(3)
    assert net(x).shape==(len(v),3)
    r=diagnose(net,(x,v,torch.cat([torch.arange(n) for n in length]),torch.full_like(v,6),None))
    assert r['safety']['start']['fail']==3 and r['timeout']['all']['fail']==375
    print('PASS')


if __name__=='__main__':
    test()
