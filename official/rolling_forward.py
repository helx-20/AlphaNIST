"""Check risk bands on subsequent training starts only, with no future fit looking back.

Use the isolated rolling_build tree on PYTHONPATH. Groups are the deployed slot
groups (each task and training rank rounds up at its own cut), not percentiles
of the outcomes or the observations collected for the classifier loss.
"""
from pathlib import Path
import sys,json

import numpy as np
from online_starts import CAP,FIELDS
from risk_bands import CUTS,groups,checksum
from search_trial import Trial,SAFETY
from refresh_fit import signature
from state_risk import digest,load


def count(cells,draw,ticks,first,stop):
    """Use each start's own inverse proposal, including when the policy changes mid-episode."""
    assert 0<first<stop<=ticks-CAP+1
    borders=draw['boundaries']
    assert first in borders and (stop in borders or stop==ticks-CAP+1)
    assert tuple(draw['fields'])==FIELDS and draw['proposal']=='rolling'
    end,_,slot,length,y,bits,_=draw['rows'].numpy().T
    born=end-length
    keep=(born>=first)&(born<stop)
    assert keep.any() and (end[keep]<=ticks).all() and ((length[keep]>0)&(length[keep]<=CAP)).all()
    j=np.searchsorted(borders,born[keep],side='right')-1
    s=slot[keep]
    n=len(cells)
    assert ((s>=0)&(s<n)).all()
    target=.2/np.bincount(cells.numpy()%5)[cells.numpy()%5]
    q=draw['laws'].numpy()
    np.testing.assert_allclose(target,q[0],rtol=1.e-13,atol=1.e-16)
    w=q[0,s]/q[j,s]
    np.testing.assert_array_equal(w.astype(np.float32).view(np.int32),bits[keep])
    assert np.isfinite(w).all() and w.min()>0 and w.max()<=2+1.e-12
    z=y[keep]
    assert np.isin(z,[1,2,3]).all()
    return np.stack([np.bincount(s,v,minlength=n) for v in
                     (w,w*(z==3),w*(z==2),w*length[keep])],1)


def measure(hist,g,prob):
    assert hist.ndim==2 and hist.shape[1]==4 and g.shape==prob.shape==(len(hist),)
    assert (hist>=0).all() and (prob>=0).all() and (prob<=1+1.e-6).all()
    assert np.isin(g,range(6)).all()
    n,s,t,l=hist.T
    f=s+t
    assert (n+1.e-6>=f).all() and (l+1.e-6>=n).all() and n.sum()>0
    def record(mask):
        m,x,y=n[mask].sum(),s[mask].sum(),t[mask].sum()
        return dict(slots=int(mask.sum()),mass=float(m),safety=float(x),timeout=float(y),
                    share=float(m/n.sum()),coverage=float((x+y)/f.sum()) if f.sum() else None,
                    rate=float((x+y)/m) if m else None)
    return dict(brier=float((prob**2 @ (n-f)+(1-prob)**2 @ f)/n.sum()),
                predicted=float(prob@n/n.sum()),observed=float(f.sum()/n.sum()),
                bands=[record(g==j) for j in range(6)],
                top={str(b):record(g<=i) for i,b in enumerate(CUTS)})


def classify(cells,info,versions,hist):
    assert 1<=versions<=2
    records=[]
    for v in [info,*info['versions'][:versions]]:
        g,p=v['groups'],v['probabilities']
        assert checksum(g)==v['group_sha'] and checksum(p)==v['probability_sha']
        np.testing.assert_array_equal(g.numpy(),groups(cells,p,'rolling').numpy())
        for k in range(5):
            h=g[cells%5==k].numpy()
            assert [(h<=i).sum() for i in range(5)]==[(len(h)*b+99)//100 for b in CUTS]
        records.append((g.numpy(),p[:,1:].double().sum(1).numpy()))
    return hist,records


def summarize(ranks):
    assert len(ranks)==2 and len(ranks[0][1])==len(ranks[1][1])
    combined=np.concatenate([h for h,_ in ranks])
    result=[]
    for arrays in zip(*(items for _,items in ranks),strict=True):
        g,p=[np.concatenate(x) for x in zip(*arrays,strict=True)]
        result.append(measure(combined,g,p))
    for v in result:
        for k in CUTS:
            assert v['top'][str(k)]['slots']==result[0]['top'][str(k)]['slots']
    return result


def run(root,updates):
    trial=Trial('rolling',66,updates)
    folder=trial.folder(root)
    yp=Path(f'rollingYield{updates}.json')
    ap=Path(f'rollingAudit{updates}.json')
    exp=json.loads(yp.read_bytes())
    audit=json.loads(ap.read_bytes())
    assert exp['audit']==digest(ap) and exp['stem']==audit['stem']==trial.stem
    start=root.parent/'rollouts'/'StableEqual20.pt'
    assert digest(start)==SAFETY
    assert signature(load(start)['model'])==audit['fits'][0]['fit']['previous']
    per_stage=[[],[]]
    for rank,(seed,r) in enumerate(zip(trial.seeds,exp['ranks'],strict=True)):
        path=folder/f'control-{seed}.pt'
        assert digest(path)==r['record'] and seed==r['seed']
        catalog=folder/f'catalog-{seed}.pt'
        cells=load(catalog)['cells']
        draw=load(path)['draw_summary']
        info=draw['band_info']
        assert info['model']==SAFETY and info['bank']==digest(catalog) and info['seed']==seed
        for j,stage in enumerate(exp['stages'][1:]):
            first,stop=stage['start'],stage['stop']
            ver=info['versions'][j]
            f=audit['fits'][j]['fit']
            assert ver['at']==f['at']<first==ver['first'] and ver['model']==f['current']
            assert f['stop']<=f['at'] and ver['first']==audit['effects'][rank][-2+j]['switch']['first']
            hist=count(cells,draw,updates*32,first,stop)
            ref=r['stages'][j+1]['uniform']
            np.testing.assert_allclose(hist.sum(0),[ref[k] for k in ('mass','safety','timeout','steps')],
                                       rtol=1.e-11,atol=1.e-7)
            per_stage[j].append(classify(cells,info,j+1,hist))
        del draw,info
    rows=[]
    for j,(ranks,stage) in enumerate(zip(per_stage,exp['stages'][1:],strict=True)):
        models=summarize(ranks)
        assert len(models)==j+2
        assert abs(models[-1]['observed']-stage['estimates']['uniform']['per_start'])<1.e-12
        rows.append(dict(start=stage['start'],stop=stage['stop'],active=j+1,models=models))
    return dict(stem=trial.stem,exposure=digest(yp),audit=digest(ap),cuts=CUTS,stages=rows)


if __name__=='__main__':
    assert len(sys.argv)==3 and int(sys.argv[2]) in (128,6000)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))
