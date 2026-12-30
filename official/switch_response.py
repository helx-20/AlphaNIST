"""Count per-command responses to first-actuation changes separately from repeats."""
from pathlib import Path
import json,sys
import numpy as np
from case_card import value
from case_pads import digest
from switch_replay import ITEMS

GR=('varied','always','same_slot_success')


def panel(records):
    p=np.array([v['bits'] for v in records])
    q=np.array([v['N'] for v in records])
    uid=np.array([v['key'] for v in records])
    safe=(p&7)==0
    force=(p&2)!=0
    assert p.shape==q.shape==(len(uid),13,8) and np.isfinite(q).all()
    np.testing.assert_array_equal(q>50,force)
    assert (p>=0).all() and (p<16).all()
    u,v=np.stack([safe.all(2),force.all(2)])
    one=np.logical_or(u[:,6:12].any(1),u[:,5])
    arm=u[:,1:5].any(1)
    pos=u[:,6:12].any(1)
    unchanged=(p[:,0]==p[:,-1]).all(1)
    stem=v[:,0]&v[:,-1]&unchanged
    back=u[:,0]&u[:,-1]&unchanged
    def freq(m):
        return [int(m.sum()),len(np.unique(uid[m]))]
    def reduce(m):
        return dict(n=freq(m),arm=freq(m&arm),tiny=freq(m&u[:,4]),flip=freq(m&u[:,5]),pose=freq(m&pos),
                    both=freq(m&pos&arm),other=freq(m&~one&~arm),
                    sameall=freq(m&u[:,6:12].all(1)),by=np.bincount(u[:,6:12].sum(1)[m],minlength=7),
                    level=[freq(m&x) for x in u.T],to_force=[freq(m&x) for x in v.T])
    return dict(n=len(records),keys=len(set(uid)),unchanged=freq(unchanged),repeat_errors=(p[:,0]!=p[:,-1]).sum(),
        repeat_force_change=(force[:,0]!=force[:,-1]).sum(),safe_all=u.sum(0),force_all=v.sum(0),mixed=(~(u|v)).sum(0),
        speed_all=((p&1)!=0).all(2).sum(0),force_stable=reduce(stem),safe_stable=reduce(back),
        changes=[[freq(stem&u[:,ix]&~u[:,iy]),freq(stem&u[:,iy]&~u[:,ix])] for ix,iy in [(6,7),(8,9),(10,11)]],
        force_N=np.quantile(q.reshape(len(records),13,8),[0,.5,1],axis=(0,2)),
        N_dif=np.abs(q[:,0]-q[:,-1]).max(),won_all=((p==8).all(2)).sum(0))


def summary(root):
    s=root/'switch120formal.json'
    r=json.loads(s.read_bytes())
    assert r['proof']['phase']=='formal'
    obj={}
    for name in GR:
        v=[w for w in r['rows'] if name==w['kind']]
        q=panel(v)
        prev=r['groups'][name]
        assert q['keys']==prev['keys'] and q['n']==prev['n']
        assert q['repeat_errors']==prev['repeat_different']
        np.testing.assert_array_equal(q['safe_all'],prev['all_safe'])
        np.testing.assert_array_equal(q['force_all'],prev['all_force'])
        obj[name]=q
    checks=[]
    for k in sorted(set(t['key'] for t in r['rows'])):
        rr=[t for t in r['rows'] if t['key']==k]
        assert len(set(t['task'] for t in rr))==1
        assert np.all(np.array([t['mesh'] for t in rr])==rr[0]['mesh'])
        sub=[[t for t in rr if (t['trial']>0)==x] for x in (True,False)]
        def count(r):
            return [len(r),sum(t['force'][0]==t['force'][-1]==8 for t in r),
                sum(t['safe'][0]==t['safe'][-1]==8 for t in r)]
        checks.append(dict(k=k,task=rr[0]['task'],lost=count(sub[0]),other=count(sub[1]),
                           hand=np.asarray(rr[0]['mesh'])[0]))
    assert len(checks)==20
    return value(dict(panels=obj,matched=checks,arms=ITEMS,digest=digest(s)))


if __name__=='__main__':
    x=summary(Path(sys.argv[1]))
    with Path(sys.argv[2]).open('x') as f:
        json.dump(x,f,sort_keys=True,allow_nan=False)
    for k,v in x['panels'].items():
        print(k,v['safe_all'],v['force_all'],v['repeat_errors'])
        print({t:v['force_stable'][t] for t in ['n','arm','tiny','flip','pose','both','by']})
