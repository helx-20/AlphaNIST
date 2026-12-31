"""Index every trigger by its action number in another replay. No extrapolation past termination."""
from pathlib import Path
import sys,json
import numpy as np
import torch
from case_card import value
from retry_audit import BASE,PHASE,read,current,hashed,digest

PANEL='c751b9d5379f4f0ed06b59cdbfc5eaeaac5eedefdd0d1aeac8bffce9c28bc89c'
FIELDS=('cut','end','interior','next_to','elsewhere','none')
DETAIL=('anchors','live','at_end','at_any','over_5','over_10','over_20','over_40',
        'anywhere','terminal','all_actions_equal','equal_same_end','passed','passed_at_any',
        'passed_at_end','passed_with_peak','passed_earlier','passed_cut_peak','end_within_5ms',
        'end_within_10ms','end_within_20ms','max_gt_100')
BINS=('all','first','to8','to32','later')


def locate(t,z,success,common):
    assert 1<=t<=375 and z.ndim==2 and z.shape[1]==32 and 1<=len(z)<=375
    assert np.isfinite(z).all() and np.min(z)>=0
    h=z>50
    hit=h.any(1)
    assert not h[:-1,-1].any()
    live=t<=len(z)
    last=live and h[t-1,-1]
    inside=live and hit[t-1]
    close=any(abs(a+1-t)==1 for a in np.flatnonzero(hit))
    key=('cut' if not live else 'end' if last else 'interior' if inside else
         'next_to' if close else 'elsewhere' if hit.any() else 'none')
    p=z[t-1] if live else np.zeros(32)
    assert (not last or t==len(z)) and not (success and h[-1,-1])
    detail=(True,live,last,inside,*[np.max(p)>q for q in (5,10,20,40)],hit.any(),
            h[-1,-1],common,common and last,success,success and inside,success and last,
            success and hit.any(),success and not live,success and not live and hit.any(),
            *[(p[-m:]>50).any() for m in (4,8,16)],np.max(p)>100)
    assert len(detail)==len(DETAIL)
    # row indexes of the nearest spike are not used as predictive inputs
    return key,np.array(detail,dtype=int)


def table(z):
    out={}
    for k,sel in zip(BINS,[lambda t:True,lambda t:t==1,lambda t:2<=t<=8,
                           lambda t:9<=t<=32,lambda t:t>32],strict=True):
        a=[(h,d) for t,h,d in z if sel(t)]
        v=dict(zip(DETAIL,sum((d for h,d in a),start=np.zeros(len(DETAIL),int)),strict=True))
        v['partition']={name:sum(h==name for h,_ in a) for name in FIELDS}
        p=v['partition']
        assert p['end']==v['at_end'] and sum(p.values())==v['anchors']==len(a)
        assert p['end']+p['interior']==v['at_any'] and p['cut']+v['live']==v['anchors']
        assert v['passed_at_end']==0 and v['at_any']<=v['anywhere']
        out[k]=v
    assert all(out['all'][k]==sum(out[g][k] for g in BINS[1:]) for k in DETAIL)
    return out


def review(root):
    f=BASE/'retry127.json'
    assert digest(f)==PANEL and digest(BASE/'phase120formal.json')==PHASE
    proof=json.loads((BASE/'phase120formal.json').read_bytes())
    retry=json.loads(f.read_bytes())
    pa=root/'case120phase'/'formala.pt'
    pb=root/'case120ease'/'formala.pt'
    assert hashed(pa)==proof['proof']['archive'] and hashed(pb)==proof['proof']['prior']
    a=read(pa)
    b=read(pb)
    assert len(a)==40 and len(b)==120
    rows={0:[],4:[]}
    for j,x in enumerate(a):
        v,n=current(x)
        sx=n.cumsum()-n
        u=x['samples'].numpy()
        assert np.array_equal(u[n.cumsum()-1,-1]>50,v==1)
        by_mode={r['m']:r for r in b[3*j:3*j+3]}
        assert set(by_mode)=={0,2,4}
        for k in rows:
            y=by_mode[k]
            assert all(x[p]==y[p] for p in ('bank','draw','block','seed','noise'))
            assert all(torch.equal(x[p],y[p]) for p in ('slots','friction','scale'))
            w,m=current(y)
            sy=m.cumsum()-m
            for i in np.flatnonzero(w==1):
                t=m[i]
                both=min(t,n[i])
                rx=slice(sx[i],sx[i]+both)
                ry=slice(sy[i],sy[i]+both)
                assert torch.equal(x['eps'][rx],y['eps'][ry])
                common=torch.equal(x['aux'][rx,7:],y['aux'][ry,7:])
                q=u[sx[i]:sx[i]+n[i]]
                rows[k].append((t,*locate(t,q,v[i]==0,common)))
    out={k:table(z) for k,z in rows.items()}
    for k,z in out.items():
        r=z['all']
        raw=proof['prior_to_observed'][str(k)]
        tab=raw['all'][1]
        assert r['anchors']==sum(tab) and r['terminal']==tab[1] and r['passed']==tab[0]
        assert r['passed_with_peak']==raw['internal'][1][0]
    # Starts contributing to both rows remain paired. The two rows are never independent samples.
    return value(dict(raw=out,analysis=PANEL,archive=retry['evidence']['phase'],
                      phase=PHASE,proof=proof['proof']['prior'],script=digest(Path(__file__))))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(review(Path(sys.argv[1])),sort_keys=True,allow_nan=False))
