"""Install only the probability vector fitted on the earlier stream reference sample."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from moment_law import strata,table

PILOT=17910
FORMAL=(('First',17100),('Second',17196),('Third',17292))
FIRST='667657d5f1db212be087198333364f7aab87d9c162d4149e44e7d62e781da927'
OLD='a8e49b195781e40a9e1a01ef3b994c82ddcb98f17ce0081c448cd198aa3e9fd8'
NEW='f998fcd05aef7e97f452364a8e165e0658d07fb50530695f5ca4b71495cb7061'
COHORT='786c75554baa06d8b445405fcbdae2b38554f118d899959ffdccd5a407701f13'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def stamp(q):
    return sha(q.astype('<f8').tobytes())


def evidence(path,expected):
    data=Path(path).read_bytes()
    assert sha(data)==expected
    return json.loads(data)


def eligible(first,both):
    assert first['mode']=='review' and first['candidate'] is None
    assert both['mode']=='both' and both['candidate'] is True
    assert first['center']==COHORT and first['size']==262144
    for key in ('center','size','policy','table','names','model','inventory'):
        assert first[key]==both[key]
    assert first['inventory']['current']['sha']==OLD and first['inventory']['fitted']['sha']==NEW
    for k in ('fit','review'):
        assert both['data'][k]==first['data'][k]
    assert len({r['sha'] for r in both['data'].values()})==3 and both['start_digests']==1728
    for k in ('review','holdout'):
        z=both['data'][k]['comparison']
        assert z['valid'] is True and z['passed'] is True
        assert z['draws']==10000 and z['invalid']==0 and z['family']==12
        v=z['differences']['fitted_minus_current']
        for axis in ('raw','adam'):
            a,b=v[axis]['joint']
            assert np.isfinite([a,b]).all() and a<=v[axis]['relative']<=b
        assert v['raw']['joint'][1]<0. and v['adam']['joint'][0]<=0.
    return first['model']['bins']


def locked(q,rows):
    assert q.shape==(262144,) and q.dtype==np.float64 and stamp(q)==OLD
    idx,n,m=strata(q)
    assert len(rows)==len(n)==10
    np.testing.assert_array_equal(n,[r['size'] for r in rows])
    np.testing.assert_allclose(m,[r['old'] for r in rows],rtol=1.e-12,atol=1.e-14)
    u=table(q,idx,n,np.array([r['new'] for r in rows],dtype=np.float64))
    assert stamp(u)==NEW and u.min()>=.5/len(q)
    return u


def change(draw,q):
    assert draw.at==draw.order==[] and len(draw.tables)==len(draw.draws)==1
    assert torch.equal(draw.q,draw.tables[0]) and torch.equal(draw.ratios,draw.ratio[None])
    assert q.shape==draw.q.shape==draw.p.shape
    assert draw.q.dtype==draw.p.dtype==torch.float64 and q.dtype==np.float64
    assert q.min()>=.5/len(q) and abs(q.sum()-1.)<2.e-11
    p=draw.p.detach().cpu().numpy()
    assert (p>0).all() and abs(p.sum()-1.)<1.e-11
    cdf=q.cumsum()
    cdf[-1]=1.
    assert np.all(np.diff(cdf)>0.)
    dev=draw.p.device
    state=draw.generator.get_state().clone()
    old_buffer=len(draw.buffer)
    # Drop unused uniforms from the setup reset. Each block resets the generator,
    # the full tape, the request journal, simulator lanes and all counters in begin().
    draw.buffer=draw.buffer[:0]
    draw.q=torch.from_numpy(q.copy()).to(dev)
    draw.cdf=torch.from_numpy(cdf).to(dev)
    draw.ratio=(draw.p/draw.q).float()
    draw.tables=[draw.q]
    draw.ratios=draw.ratio.unsqueeze(0)
    assert torch.equal(state,draw.generator.get_state())
    np.testing.assert_array_equal(draw.ratio.cpu().numpy(),(p/q).astype(np.float32))
    assert float(draw.ratio.max())*4/3<2.8 and not len(draw.buffer)
    return old_buffer


def install(draw,path,expected,actor,original,decision):
    z=evidence(path,expected)
    first=evidence(Path(path).with_name('moment76review.json'),FIRST)
    rows=eligible(first,z)
    assert first['policy']==actor and first['table']==original
    assert z['data']['review']['sha']==decision
    assert z['data']['holdout']['file']=='capacity76formal.json'
    assert sha(Path(path).with_name('capacity76formal.json').read_bytes())==z['data']['holdout']['sha']
    old=draw.q.detach().cpu().numpy()
    q=locked(old,rows)
    discarded=change(draw,q)
    assert stamp(draw.q.detach().cpu().numpy())==NEW
    return dict(old=OLD,new=NEW,baseline=FIRST,gate=expected,discarded=discarded)
