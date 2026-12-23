"""Check units, pairing, repeat controls and common noise for the frozen probes."""
import numpy as np
import torch

from probe_effect import FIXED_SCALE,noise_match,plan,score
from policy_probe import RECIPES
from test_policy_probe import reject


def test_formulas():
    ids=np.tile(np.arange(20),(1,5,1))
    keys=['start','end','start_repeat','end_repeat',*RECIPES]
    x={name:np.zeros_like(ids,dtype=bool) for name in keys}
    x['end'][...,:10]=1
    x['middle'][...,:5]=1
    x['early'][...,-5:]=1
    x['average'][...,:15]=1
    x['start_repeat'][...,:5]=1
    x['end_repeat'][...,:5]=1
    x['late'][...,:2]=1
    r=score(x,ids,False,100)
    s=score(x,ids,True,100)
    assert set(r)==set(plan())==set(s)
    assert r['end_minus_start']['net']==50 and s['end_minus_start']['net']==0
    assert r['scale_change_at55']['net']==25 and r['scale_change_at59']['net']==40
    assert r['mean_change_at55scale']['net']==10 and r['mean_change_at59scale']['net']==25
    assert r['interaction']['net']==15
    assert r['average_minus_middle']==s['average_minus_middle']
    assert r['average_minus_end']['net']==25
    y=r['average_minus_single_mean']
    assert y['net']==55 and y['divisor']==5 and y['by_task']==[11.]*5
    assert s['average_minus_single_mean']['net']==60
    assert y['macro']['interval'][0]<=55<=y['macro']['interval'][1]
    # Per-trial averaging must retain cancellation for identical single-policy outcomes.
    for k in FIXED_SCALE:
        x[k]=x['average'].copy()
    q=score(x,ids,False,100)['average_minus_single_mean']
    assert q['macro']['interval']==[0.,0.] and q['net']==0
    # Every pair of adjacent lanes shares a slot with equal and opposite differences.
    ids//=2
    for k in FIXED_SCALE:
        x[k][...]=np.arange(20)%2==1
    x['average'][...]=np.arange(20)%2==0
    q=score(x,ids,False,100)['average_minus_single_mean']
    assert q['macro']['interval']==[0.,0.]


def test_noise():
    g=torch.Generator().manual_seed(71)
    sample=lambda:torch.randn((375,20,8),generator=g)
    u=sample()
    s=torch.linspace(.03,1.,8)
    t=s.flip(0)
    def row(std):
        mu=sample()*12.
        a=mu+std*u
        return dict(raw=a,noise=(a-mu)/std,bound=torch.ones(7))
    a,b=row(s),row(t)
    result=noise_match(a,b,s,t)
    assert result['n']==u.numel() and result['max_abs']>0 and result['max_relative_to_bound']<1
    b['noise']=b['noise'].roll(1,0)
    reject(lambda:noise_match(a,b,s,t))


if __name__=='__main__':
    test_formulas()
    test_noise()
    print('PAIRED_PROBES_OK')
