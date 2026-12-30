"""Check whether random starts actually fall within the requested grasp region. Units are mm."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from case_original import collect,SEEDS,digest,TAGS
from case_mechanics import BANK
from five_banks import BANKS
from case_card import original,value
from case_pads import gripper,geometry,FILES

PIN={'nist_reset_env_cfg.py':'ab1e32a7c52cebe35e214060baaf1aef4ce70ea41757109268cbd65b9f112bae',
     'mdp/variant_events.py':'0bf66dd3295516cf8ad300654a7be1ada461cf549caa5a1324e18441179adf5b',
     'nist_presets.py':'5936a6bd94a08b99868cf709b943000f04948f75033d684b3d5e1bd7ba34fc02',
     'assembly_keypoints.py':'aa2f3ceead58a057908d3b84d6df359a05bf7959a1fa5ef07711d8cf85db4384'}
CIRCLE=np.linalg.norm([5.,5.,25.])
LIMIT=CIRCLE+1.+214*np.sin(.05/2)
LIM=[0,LIMIT,100,150,250,1e4]
HERE=Path(__file__).resolve().parent


def bank(f,expect):
    assert digest(f)==expect
    u=torch.load(f,weights_only=True,map_location='cpu')
    return u['state'].numpy(),u['cells'].numpy()


def gap(s,c,ge):
    assert s.shape==(len(c),72) and np.isfinite(s).all() and np.all((0<=c)&(c<35))
    dist=np.zeros(len(c))
    free=np.zeros(len(c))
    for j in range(0,len(c),8192):
        k=slice(j,j+8192)
        t=c[k]%5
        p,tips=gripper(s[k],t,ge[0])
        dist[k]=np.linalg.norm(p,axis=1)
        # Lower bound on finger-pad to workpiece distance by circumscribed spheres.
        rad=np.array([np.linalg.norm(ge[1][name].vertices,axis=1).max() for name,_ in FILES])
        free[k]=np.minimum.reduce([np.linalg.norm(ctr-s[k,59:62].astype(float)*1000,axis=1)
                                  -np.linalg.norm(h)-rad[t] for ctr,r,h in tips])
    return dist,free


def evalgap(root,ge):
    z,proof=collect(root)
    assert proof==json.loads((HERE/'caseHistory119.json').read_bytes())['prior']
    cases=original(z)
    s,c=map(np.concatenate,zip(*[bank(root/'fiveBanks'/str(k)/'bank.pt',BANKS[k]) for k in SEEDS]))
    g=z['slotid'].ravel()
    assert np.array_equal(c[g]//5,z['tag'].ravel())
    d,free=gap(s,c,ge)
    a=z['a'].reshape(-1,14)
    y=a[:,6]
    total=lambda mask:np.bincount(g[mask],minlength=len(c))
    times=total(y>=0)
    wins=total(y==0)
    anywin=total((a==0).any(1))
    assert (y>0).sum()==396 and (times>0).sum()==37530
    def summary(sel):
        mask=sel[g]
        fail=mask&(y>0)
        return dict(bank=sel.sum(),unique=np.sum(sel&(times>0)),trials=mask.sum(),
                    counts=np.bincount(y[mask],minlength=5),mixed=sel[(wins>0)&(wins<times)].sum(),
                    no_same=total(fail)[wins==0].sum(),no14=total(fail)[anywin==0].sum(),
                    clear_trials=(mask&(free[g]>0)).sum(),clear_counts=np.bincount(y[mask&(free[g]>0)],minlength=5))
    random=c//5==0
    def split(sel):
        return [summary(sel&(d>=lo)&(d<hi)) for lo,hi in zip(LIM,LIM[1:])]
    def rec(mask):
        indexes=np.unique(g[mask&(y>0)])
        ids={z['slotid'][k]:r['rare'] for k,r in cases.items()}
        return [dict(rare=ids[i],task=c[i]%5,tag=c[i]//5,gap=d[i],outside=max(0,d[i]-CIRCLE),
                     clear=free[i],n=times[i],won=wins[i],won_any=anywin[i],
                     counts=np.bincount(y[g==i],minlength=5)) for i in indexes]
    falls=json.loads((HERE/'fall120.json').read_bytes())['rows']
    labels={row['case']:k for k,b in falls.items() for row in b}
    picked={r['number']:z['slotid'][k] for k,r in cases.items() if r['number'] in labels}
    for h,i in picked.items():
        assert labels[h]=='R%02d'%next(r['rare'] for r in cases.values() if r['number']==h)
    rows=rec(np.isin(g,list(picked.values())))
    assert len(rows)==7 and sum(r['counts'][2] for r in rows)==len(picked)==23
    return dict(all=summary(random),by_gap=split(random),tasks=[split(c==k) for k in range(5)],
                nonrandom=[summary(c//5==k) for k in range(1,7)],falls=rows,
                far=rec((random&(d>=100))[g]),proof=proof)


def main(root,lab,cfg):
    for p,v in PIN.items():
        assert digest(cfg/p)==v
    assert TAGS[0]=='start_random' and LIMIT<32.34
    ge=geometry(lab)
    s,c=bank(root/'target20'/'pool62'/'shared.pt',BANK)
    assert len(c)==262144
    d,free=gap(s,c,ge)
    def histogram(mask):
        return np.histogram(d[mask],LIM)[0]
    train=dict(total=histogram(c//5==0),free=histogram((c//5==0)&(free>0)),tasks=[histogram(c==k) for k in range(5)])
    ev=evalgap(root,ge)
    assert sum(r['trials'] for r in ev['by_gap'])==ev['all']['trials']
    for k,row in enumerate(ev['by_gap']):
        for key in ('bank','trials','counts','unique','clear_trials','mixed','no_same','no14'):
            np.testing.assert_array_equal(sum(t[k][key] for t in ev['tasks']),row[key])
    return value(dict(config=PIN,training=BANK,radius=CIRCLE,compare=LIMIT,edges=LIM,train=train,original=ev))


if __name__=='__main__':
    res=main(*map(Path,sys.argv[1:4]))
    with Path(sys.argv[4]).open('x') as w:
        json.dump(res,w,sort_keys=True,allow_nan=False)
    print(res['train']['total'])
    for r in res['original']['by_gap']:
        print(r['bank'],r['unique'],r['counts'],r['no14'])
    for r in res['original']['falls']:
        print(r['rare'],round(r['gap'],1),round(r['clear'],1),r['counts'])
