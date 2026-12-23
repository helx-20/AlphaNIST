"""Check the activated uniform law independently of the loaded risk-table candidate."""
import torch

from flat_source import law
from target_training import fingerprint


def uniform_table(p,parent,entry):
    assert fingerprint([p,parent])==entry['donor_table']
    assert fingerprint([(p/parent).float()])==entry['donor_ratio']
    q=torch.full_like(p,1./262144)
    assert entry['donor_table']!=entry['table']==fingerprint([p,q])
    assert entry['ratio']==fingerprint([(p/q).float()])
    law(p,q,(p/q).float())
    return q


def draws(rec,p,q,seed):
    s=rec['draw_summary']
    assert rec['seed']==seed and s['seed']==760000+seed
    assert torch.equal(rec['p'],p) and torch.equal(rec['q'],q)
    law(p,q,(p/q).float())
    assert s['after']==[] and torch.equal(s['versions'],q.unsqueeze(0))
    u=s['uniforms']
    assert u.dtype==torch.float64 and u.shape==(s['total'],) and s['total']>=4096
    assert (u>=0).all() and (u<1).all()
    ids=(u*262144).long()
    assert torch.equal(ids,s['resets'][:,1]) and torch.equal(rec['first'],ids[:4096])
    assert torch.equal(s['resets'][:4096,0],torch.arange(4096))
    return [fingerprint([v]) for v in (u[:4096],ids[:4096],(p/q).float()[ids[:4096]])]
