"""Measure risk sampling on a fixed set of future rates, splitting on prior records only."""
from pathlib import Path
import sys,json
import numpy as np
import torch
from risk_match import (PINS,HISTORY,collect,load_future,checked,receipts,measure,
                        STATS,fingerprint,probability,digest,labels)

REF='b33b2d8319e03a8d427e502f479f4b3510ca18b798978b4d808c5026bb9a730c'
TASKS=['gear_mesh_large','peg_insert_16mm','peg_insert_12mm','rod_insert_8mm','rj45']


def describe(g,w,y):
    u=w[g]
    m=float(u.sum())
    assert m>0 and np.isfinite(m)
    z=u@y[g]
    np.testing.assert_allclose(z[3],z[:3].sum(),rtol=1e-11,atol=1e-15)
    return dict(mass=m,events=(10000*z).tolist(),conditional=(10000*z/m).tolist())


def group(t,g,p,q,y):
    assert g.dtype==np.bool_ and g.shape==p.shape==q.shape==t.shape
    rows={}
    # q_matched preserves the mass of each task inside this group.
    # It varies initial-state selection only within each task and group.
    matched=np.zeros_like(q)
    for i,name in enumerate(TASKS):
        j=(t==i)&g
        if not j.any():
            continue
        a,b=describe(j,p,y),describe(j,q,y)
        matched[j]=q[j]*(a['mass']/b['mass'])
        rows[name]=dict(n=int(j.sum()),p=a,q=b)
    a,b,c=describe(g,p,y),describe(g,q,y),describe(g,matched,y)
    assert sum(row['n'] for row in rows.values())==int(g.sum())
    np.testing.assert_allclose(c['mass'],a['mass'],rtol=1e-12)
    for key,r in [('p',a),('q',b)]:
        np.testing.assert_allclose(sum(v[key]['mass'] for v in rows.values()),r['mass'],rtol=1e-11)
        np.testing.assert_allclose(np.sum([v[key]['events'] for v in rows.values()],0),r['events'],rtol=1e-11,atol=1e-10)
    np.testing.assert_allclose(np.sum([v['p']['mass']*np.array(v['q']['conditional']) for v in rows.values()],0),c['events'],rtol=1e-11,atol=1e-10)
    assert a['events'][0]>0
    mass_ratio=b['mass']/a['mass']
    inside=b['conditional'][0]/a['conditional'][0]
    multiple=b['events'][0]/a['events'][0]
    assert abs(mass_ratio*inside-multiple)<1e-11
    return dict(n=int(g.sum()),p=a,q=b,q_matched=c,mass_ratio=mass_ratio,within=inside,
                within_task=c['conditional'][0]/a['conditional'][0],multiple=multiple,tasks=rows)


def history_bins(hist):
    labels(hist)
    n,f,h=hist[:,[1,2,4]].T
    assert n.min()>0
    return dict(all=n>0,seen=h>0,no_contact=h==0,other_only=(h==0)&(f>0),success_only=f==0)


def analyze(t,hist,p,q,new):
    y=measure(new)
    b=history_bins(hist)
    out={name:group(t,g,p,q,y) for name,g in b.items()}
    for name,l,r in [('all','seen','no_contact'),('no_contact','success_only','other_only')]:
        assert np.array_equal(b[l]|b[r],b[name]) and not (b[l]&b[r]).any()
        assert out[name]['n']==out[l]['n']+out[r]['n']
        for key in ('p','q'):
            for metric in ('mass','events'):
                np.testing.assert_allclose(out[name][key][metric],np.array(out[l][key][metric])+out[r][key][metric],rtol=1e-10,atol=1e-11)
    return out


def run(root):
    ref=Path('riskMatch109.json')
    assert digest(ref)==REF
    windows=json.loads(ref.read_bytes())['windows']
    a,c,x=collect(root,80)
    b,e,y=collect(root,84)
    assert b['previous']==a['actor'] and np.array_equal(c,e)
    old=x+y
    t=c%5
    assert old[:,1].sum()==35728420 and old[:,2].sum()==979615
    file=root/b['job']/'risk-128000.pt'
    expect=b['risk']
    out={}
    assert list(PINS)==[88,92,96,100]
    for k in PINS:
        d,h=receipts(k,'P')
        assert h[d['stem']+'.json']==PINS[k] and d['reference']['risk']==expect
        score=checked(file,expect)['scores']
        base=windows[str(k)]
        assert base['age']==1000*(k-4) and expect==base['risk'] and fingerprint([score])==base['scores']
        p0=.2/torch.bincount(torch.from_numpy(t))[torch.from_numpy(t)].double()
        q0=.5/len(t)+.5*score/score.sum()
        assert fingerprint([p0,q0])==d['reference']['table']==base['table']
        assert fingerprint([(p0/q0).float()])==d['reference']['ratio']
        p,q=probability(t,score.numpy(),np.ones(len(t),dtype=np.int64))
        np.testing.assert_allclose(p,p0.numpy(),rtol=1e-12,atol=0)
        np.testing.assert_allclose(q,q0.numpy(),rtol=1e-12,atol=0)
        old_n=int(old[:,1].sum())
        new=load_future(root,k,c)
        assert new[:,1].sum()==base['completed'] and labels(new).sum(0).tolist()==base['events']
        data=analyze(t,old,p,q,new)
        for w in ('p','q'):
            np.testing.assert_allclose(data['all'][w]['events'],np.array(base['laws']['P_'+w]['outcome'])*10000,rtol=1e-11)
        realized=(new[:,[4,3,2]].sum(0)*10000.0/new[:,1].sum()).tolist()
        out[k]=dict(start=k-4,history_n=old_n,history_min=int(old[:,1].min()),completed=int(new[:,1].sum()),
                    risk=expect,table=base['table'],groups=data,observed_contact_safety_failed=realized)
        old=old+new
        file=root/d['stem']/'risk-128000.pt'
        expect=d['refresh'][-1]['sha']
    return dict(history=HISTORY,arms=PINS,ref=REF,columns=STATS,tasks=TASKS,windows=out)


if __name__=='__main__':
    torch.set_num_threads(4)
    print(json.dumps(run(Path(sys.argv[1])/'target20'/'search'),indent=2,allow_nan=False))
