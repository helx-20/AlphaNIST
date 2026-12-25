"""Switch to the precommitted 25% slot predictor without changing any reset randomness."""
from pathlib import Path
import io
import numpy as np
from proposal_draw import OLD,NEW,FIRST,sha,stamp,eligible,evidence,change,locked

PILOT=20910
FORMAL=(('First',20100),('Second',20196),('Third',20292))
GATE='4f48573e8a609015b24c535b7f6a69519e93d16263a063c0c59da34b700273da'
FIT='3cc9e071bfaf7604ed9d4abc703e85da8bc0e22d9da0b0a727f1ee406fef4a47'
REVIEW='0ee52845e29bff5b04fb098c93b9d387972045d210de015cecdf8594c3655315'
INPUTS='402c7f6a20c988c68421d2b59e6190c7a3f5f1a9dfb35909aa78d95a99873e49'
SLOT='99d0674aa15cd824e2d70e3669546b0247152efdd8d338a18c12cd5fce0e5c32'
ARRAY='fa1b84112c2d6d102c8fb294db1d1d0117944984d95dee90cc4dcd76c3f653cb'


def accept(fit,review):
    assert fit['slots']==262144 and fit['examples']==152208
    assert fit['inputs']==review['source']==INPUTS and fit['file']==ARRAY
    assert review['fit']==FIT and review['columns']==['slot','deciles','uniform','original']
    law=fit['law']
    assert law['combination']==.25 and law['sha']==review['q']==SLOT
    assert law['source']==OLD and law['deciles']==NEW
    assert law['grid']==[0.,.25,.5,.75,1.] and np.isfinite(law['cost']).all()
    assert len(law['cost'])==5 and np.argmin(law['cost'])==1
    s=review['stats']
    assert s['valid'] is True and s['improved'] is True and s['same'] is False
    assert s['family']==s['planned']==12 and s['reps']==10000 and s['seed']==8025123
    for k in ('review','holdout'):
        diff=s['rows'][k]['deciles']
        for a in ('raw','adam'):
            x=diff[a]
            assert np.isfinite([*x['joint'],x['value'],x['sd']]).all() and x['sd']>0.
            assert x['joint'][0]<=x['value']<=x['joint'][1]
        assert diff['raw']['joint'][1]<0. and diff['adam']['joint'][0]<=0.


def probabilities(path,ten):
    fit=evidence(path/'slotFit80.json',FIT)
    review=evidence(path/'slotReview80.json',REVIEW)
    accept(fit,review)
    data=(path/'slotQ80.npy').read_bytes()
    assert sha(data)==ARRAY
    q=np.load(io.BytesIO(data),allow_pickle=False)
    assert q.shape==ten.shape==(262144,) and q.dtype==ten.dtype==np.float64
    assert stamp(q)==SLOT and stamp(ten)==NEW
    assert np.isfinite(q).all() and q.min()>=.5/len(q) and abs(q.sum()-1.)<2.e-11
    law=fit['law']
    np.testing.assert_allclose([np.abs(q-ten).sum()/2,q.min()*len(q),q.max()*len(q)],
                               [law['variation'],law['smallest'],law['largest']],rtol=0.,atol=1.e-13)
    return q


def install(draw,path,expected,actor,original,decision):
    assert expected==GATE
    root=Path(path).parent
    z=evidence(path,GATE)
    first=evidence(root/'moment76review.json',FIRST)
    rows=eligible(first,z)
    assert first['policy']==actor and first['table']==original
    assert z['data']['review']['sha']==decision
    assert z['data']['holdout']['file']=='capacity76formal.json'
    assert sha((root/'capacity76formal.json').read_bytes())==z['data']['holdout']['sha']
    ten=locked(draw.q.detach().cpu().numpy(),rows)
    q=probabilities(root,ten)
    discarded=change(draw,q)
    assert stamp(draw.q.detach().cpu().numpy())==SLOT
    return dict(old=OLD,deciles=NEW,new=SLOT,baseline=FIRST,gate=expected,fit=FIT,review=REVIEW,discarded=discarded)
