"""Audit the paired first episodes of the frozen RJ45 follow-through."""
from pathlib import Path
import json
import sys
import torch

from drift_first import SEED,FLAGS,plan
from drift_first_report import audit as audit_first
from drift_follow import HORIZON,LANES,SOURCE,ORDER,first_terminal
from state_risk import digest,load


def labels(tape):
    length,f=first_terminal(tape)
    bad=f[:,1:4].any(1)
    clean=f[:,4]&~bad
    timeout=~bad&~f[:,4]&f[:,5]
    assert (length[f[:,5]]==HORIZON).all()
    m=torch.stack((bad&(length==1),bad&(length==2),bad&(length>=3)&(length<=5),
                   bad&(length>5),timeout,clean),1)
    assert (m.sum(1)==1).all()
    return m


def counts(y):
    assert y.ndim==2 and y.shape[1]==6
    keys=['unsafe_first','unsafe_second','unsafe_3_5','unsafe_later','timeout','clean']
    return dict(trials=len(y),**dict(zip(keys,y.sum(0).tolist(),strict=True)))


def paired(a,b):
    assert a.shape==b.shape
    first=a[:,0]
    x,y=a[:,-1],b[:,-1]
    ab=dict(original=counts(a),hold=counts(b),
            after_failure=counts(b[first]),after_other=counts(b[~first]),
            gained=int((~x&y).sum()),lost=int((x&~y).sum()),
            both=int((x&y).sum()),neither=int((~x&~y).sum()))
    assert ab['gained']-ab['lost']==ab['hold']['clean']-ab['original']['clean']
    assert ab['after_failure']['trials']==ab['original']['unsafe_first']
    return ab


def magnitude(d,key,group):
    orig=d['rows'][key]
    capped=d['rows'][key+'_cap']
    a=orig['actions'][:,:7].double()
    bad=orig['flags'][:,1:4].any(1)
    b=capped['flags'][:,1:4].any(1)
    amp=(a/d['bound']).abs().amax(1)
    high=amp>1
    def row(m):
        return dict(trials=int(m.sum()),over=int((m&high).sum()),
                    mean_norm=float(a[m].norm(dim=1).mean()) if m.any() else None,
                    mean_max_ratio=float(amp[m].mean()) if m.any() else None)
    return dict(unsafe=row(bad&group),other=row(~bad&group),
                rescued=int((bad&~b&group).sum()),new=int((~bad&b&group).sum()),
                flipped_below=int(((bad!=b)&~high&group).sum()))


def audit(data,old):
    assert data['horizon']==HORIZON and data['seed']==SEED and data['source']==SOURCE
    assert data['models']==old['models'] and data['panel']==old['panel']
    assert torch.equal(data['slots'],old['slots'])
    assert len(data['warm'])==64 and list(data['rows'])==list(ORDER)
    focus=old['focus']
    slots=old['slots']
    pick=torch.isin(slots,focus)
    noise=data['rows']['53000']['noise']
    events={}
    details={}
    for k,r in data['rows'].items():
        f=r['flags']
        assert f.shape==(HORIZON,LANES,len(FLAGS))
        assert r['signature']==old['base'] and torch.equal(r['action'],old['rows'][k]['actions'])
        z=r['noise']
        assert z.shape==(HORIZON,LANES,8) and z.dtype==torch.float32 and torch.isfinite(z).all()
        torch.testing.assert_close(z,noise,atol=2.e-5,rtol=1.e-5)
        stock=k[-5:]
        params=old['policy'][int(stock)]
        draw=old['rows'][stock]['actions']
        eps=(draw-params['mean'])/params['sd']
        torch.testing.assert_close(z[0],eps,atol=2.e-5,rtol=1.e-5)
        events[k]=labels(f)
        different=(old['rows'][k]['flags']!=f[0]).any(1)
        details[k]=dict(max_noise_error=float((z-noise).abs().max()),
                        changed_flags=int(different.sum()),
                        changed_unsafe=int((events[k][:,0]!=old['rows'][k]['flags'][:,1:4].any(1)).sum()))
    def compare(mask):
        return {k:paired(events[k][mask],events['hold_grip_'+k][mask]) for k in ('53000','54000')}
    oldforce=old['rows']['53000']['force']
    newforce=old['rows']['repeat_53000']['force']
    return dict(interventions=details,focus=compare(pick),other=compare(~pick),
                by_slot={str(int(s)):compare(slots==s) for s in focus},
                magnitude={k:magnitude(old,k,pick) for k in ('53000','54000')},
                force_change_over_1n=int(((oldforce-newforce).abs()>1).sum()))


def run(root):
    focus,ids,models,panel=plan(root)
    base=root/'balanced20'/'drift53000'
    assert digest(base/'first.pt')==SOURCE
    old=load(base/'first.pt')
    assert old['panel']==panel and old['models']=={it:digest(p) for it,p in models.items()}
    audit_first(old,focus,ids)
    d=load(base/'follow.pt')
    return dict(source=SOURCE,trace=digest(base/'follow.pt'),panel=panel,models=d['models'],
                seed=d['seed'],horizon=HORIZON,warm=d['warm'],**audit(d,old))


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,indent=2))
