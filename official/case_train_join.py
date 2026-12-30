"""Join the read-only training audit to per-slot exposures. No data feed to sampling or optimization."""
from pathlib import Path
import sys,json
import numpy as np
from case_train_rows import COLS,TAGS,SPLITS,N,TICKS,WIDTH,origin,digest,tally


def masks(c,h,goal,mechanical,rootx):
    n,f,contact=h[:,1],h[:,2],h[:,5]
    mixed=(f>0)&(f<n)
    out=dict(all=n>0,won=f==0,lost=f==n,all1=contact==n,mixed1=mixed&(contact>0),
             often1=mixed&(10*contact>=n),other_mix=mixed&(contact==0),
             ready=goal,ready1=goal&(contact>0),gear_lost=(c%5==0)&(n==f),
             random_lost=(c//5==0)&(n==f),random_left=(c//5==0)&(rootx<.1))
    assert np.all(sum(out[k].astype(int) for k in ('won','lost','mixed1','other_mix'))==1)
    if mechanical is not None:
        assert mechanical.shape==c.shape and np.isin(mechanical,np.arange(16)).all()
        flags=((mechanical[:,None]>>np.arange(4))&1)
        score=flags.sum(1)
        assert (score<=4).all()
        both=(flags[:,[0,2]]&flags[:,[1,3]]).any(1)
        out.update(all4=score==4,some=(score>0)&(score<4),none=score==0,
                   any_hit=score>0,dual=both,one_cmd=(flags[:,0]==flags[:,2])&(flags[:,1]==flags[:,3])&(score==2))
        for k in ('all4','some','none','dual'):
            for j in ('won','lost','all1','mixed1','often1','other_mix','ready'):
                out[k+'_'+j]=out[k]&out[j]
        out['ever1_no_mechanical']=(score==0)&(contact>0)
        for i in range(5):
            for k in ('all4','some','none'):
                out[k+str(i)]=out[k]&(c%5==i)
    return out


def bench(c,h,m,goal,d):
    n,f,a=h[:,1],h[:,2],h[:,5]
    weight=.2/np.bincount(c%5)[c%5]
    def one(mask):
        return dict(slots=int(mask.sum()),hist=h[mask].sum(0).tolist(),base=float(weight[mask].sum()),
           target=float((m*weight/8)[mask].sum()),task=np.bincount(c[mask]%5,minlength=5).tolist(),
           tag=np.bincount(c[mask]//5,minlength=7).tolist(),full_bad=int((mask&(n==f)).sum()),
           full_force1=int((mask&(n==a)).sum()),ever_force1=int((mask&(a>0)).sum()),ready=int((mask&goal).sum()))
    return {k:one(v) for k,v in d.items()}


def brief(raw,price,p,d,full):
    assert raw.shape==(2,len(COLS),N) and price.shape==(6,N)
    assert (raw>=0).all() and np.isfinite(raw).all() and (price>=0).all() and np.isfinite(price).all()
    totals=raw.sum(0)
    totals[-6:]=price
    assert np.array_equal(totals[-6],totals[-5])
    assert (totals[-6]<=totals[COLS.index('fail1')]).all()
    assert (totals[COLS.index('safety')]+totals[COLS.index('timeout')]==totals[COLS.index('fail')]).all()
    assert (totals[COLS.index('acted')]>=totals[COLS.index('finish')]).all()
    def collapse(mask):
        i=np.where(mask)[0]
        def stage(x):
            values=x[:,i].sum(1)
            return dict(on=int(np.sum(x[4,i]>0)),won=int(np.sum(x[2,i]>x[5,i])),
                        any_failure=int(np.sum(x[5,i]>0)),only_losses=int(np.sum((x[2,i]>0)&(x[2,i]==x[5,i]))),
                        **{k:(int(a) if k in ('draw','steps','finish','acted','fail','safety','fail1','timeout',
                                            'force1_low','force1_high') else float(a)) for k,a in zip(COLS,values,strict=True)})
        allrows=stage(totals)
        out=dict(both=allrows,p=float(p[i].sum()))
        if full:
            normal=stage(raw[0])
            rerun=stage(raw[1])
            out.update(normal=normal,retry=rerun)
            for k in COLS[:-6]:
                assert np.isclose(normal[k]+rerun[k],allrows[k])
            assert normal['force1_high']+rerun['force1_low']==allrows['force1_high']
            assert normal['force1_low']+rerun['force1_high']==allrows['force1_low']
        return out
    return {k:collapse(m) for k,m in d.items()}


def audit(root,folder,src):
    from dense_exposure import BANK,checked
    c,h,m,goal=origin(root)
    rx=checked(root/'target20/pool62/shared.pt',BANK)['state'].numpy()[:,59]
    mech=None if src is None else np.fromfile(src,dtype=np.uint8)
    b=masks(c,h,goal,mech,rx)
    bm=bench(c,h,m,goal,b)
    out={}
    windows={}
    checks={}
    for tag,title in TAGS.items():
        u,v=0,0
        points=[]
        for seed in SPLITS:
            f=folder/f'{tag}{seed}.npz'
            record=Path(title+f'GrowplainS{seed}U4000.json')
            with np.load(f,allow_pickle=False) as r:
                assert np.array_equal(r['c'],c) and np.array_equal(r['h'],h) and np.array_equal(r['m'],m)
                assert np.array_equal(r['goal'],goal) and r['proof'].item()==digest(record)
                assert r['fields'].tolist()==COLS
                checks[record.name]=r['proof'].item()
                raw=r['stats']
                bounds=r['bounds']
                p=r['p']
            assert raw[:,1].sum()==2*TICKS*WIDTH
            if seed>SPLITS[0]:
                np.testing.assert_array_equal(p,prev)
            prev=p
            u=u+raw
            v=v+bounds
            points.append(brief(raw,bounds,p,{k:o for k,o in b.items() if k in (
                 'all','all1','mixed1','often1','ready','all4','some','none','lost','random_lost','dual','any_hit')},False))
        windows[tag]=points
        out[tag]=brief(u,v,p,b,tag=='A')
        for k,w in out[tag].items():
            assert abs(w['p']-bm[k]['base' if tag=='P' else 'target'])<1.e-12
        assert out[tag]['all']['both']['steps']==8*TICKS*WIDTH
    return dict(bank=BANK,methods=TAGS,receipts=checks,by_group=bm,totals=out,stages=windows,
                mechanical=None if src is None else digest(Path(src)))


if __name__=='__main__':
    root,folder,src=sys.argv[1:]
    print(json.dumps(audit(Path(root),Path(folder),None if src=='none' else src),allow_nan=False,sort_keys=True))
