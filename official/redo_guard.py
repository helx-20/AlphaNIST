"""Early replay checks and an exception path for a float32 rounded probability sum."""
import json
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import torch


def corrected(original, logits, predictions):
    assert len(logits)==len(predictions)==2
    assert original.dtype==torch.float64 and original.ndim==1 and original.device.type=='cpu'
    assert torch.isfinite(original).all() and (original>=0).all()
    mask=original>1.
    if not mask.any():
        return original
    tol=3.e-7
    assert (original<=1.+tol).all()
    success=[]
    for x,p in zip(logits,predictions,strict=True):
        assert x.shape==p.shape==(len(original),3) and x.dtype==p.dtype==torch.float32
        assert torch.isfinite(x).all() and torch.isfinite(p).all()
        assert (p>=0).all() and (p<=1).all()
        torch.testing.assert_close(p.double().sum(1),torch.ones_like(original),rtol=0.,atol=tol)
        assert torch.equal(x.softmax(1),p)
        success.append(x[mask].double().softmax(1)[:,0])
    y,z=predictions
    assert torch.equal(original,(y[:,1:].double().sum(1)+z[:,1:].double().sum(1))*.5)
    result=original.clone()
    result[mask]=1.-.5*(success[0]+success[1])
    assert torch.isfinite(result).all() and (result>=0).all() and (result<=1).all()
    assert torch.equal(result[~mask],original[~mask])
    return result


@lru_cache
def reference():
    body=Path(__file__).with_name('redo_reference.json').read_bytes()
    assert sha256(body).hexdigest()=='b750cbb49f412496fcd491dd120af97731c402bbf1174684f07f3f743676adb7'
    d=json.loads(body)
    assert d['stem']=='SearchGrowplainS74U4000' and d['updates']==4000
    return d['actions']


def check(seed,tick,before,after=None,action=None):
    assert seed in (74,75) and 0<=tick<=32
    record=reference()[seed-74]
    assert record['seed']==seed
    if tick==32:
        assert before==record['update'] and after is None and action is None
    else:
        assert before==record['before'][tick] and after==record['after'][tick],(seed,tick,'stream')
        assert tick>0 or action==record['actions'][0],(seed,tick,'initial action')
