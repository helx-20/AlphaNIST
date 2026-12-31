"""Compare observed co-motion at six starts. Does not infer contact or censor prior verdicts."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from case_card import original,collect,SEEDS,distance,value
from case_original import classify
from case_check import batches
from release_path import extract
from ease_check import BASE
from pose_check import metrics
from case_pads import digest

COHORT='af748a738a93adeec1f6c34bfa780daf7d9890b6cb71b62b32753f8ed2bad75b'
IDS=(66,123,200,263,301,310)
GROUPS=('supplement','new','again','half')
LIMITS=(10,15,25)
DUR=5
TARGET=20


def tracks(p):
    assert p.ndim==2 and p.shape[1]==21 and 0<len(p)<=375
    q=distance(metrics(p))
    gap=np.linalg.norm(p[:,8:11].astype(float),axis=1)*1000
    root=p[:,12:15].astype(float)*1000
    hand=p[:,18:21].astype(float)*1000
    return q,gap,root,hand


def rise(gap,root,hand,r,steps=DUR):
    # Within each contiguous window where the hand is close, the hand and part
    # must be at least TARGET mm above their respective positions at one common earlier tick.
    assert gap.shape==root.shape==hand.shape and gap.ndim==1
    assert np.isfinite([gap,root,hand]).all()
    ok=np.r_[False,gap<=r,False].astype(np.int8)
    edges=np.diff(ok)
    up=[0.,None,None]
    n=0
    for a,b in zip(*map(np.flatnonzero,(edges==1,edges==-1)),strict=True):
        n=max(n,b-a)
        if b-a<steps:continue
        for k in range(a+steps-1,b):
            v=np.minimum(root[k]-root[a:k-steps+2],hand[k]-hand[a:k-steps+2])
            j=v.argmax()
            if v[j]>up[0]:up=[v[j],int(j+a)+1,int(k)+1]
    return dict(mm=up[0],a=up[1],b=up[2],longest=n)


def run_motion(p,ini):
    q,gap,root,hand=tracks(p)
    lifts=[rise(gap,root[:,2],hand[:,2],r) for r in LIMITS]
    assert lifts[0]['mm']<=lifts[1]['mm']<=lifts[2]['mm']
    k=min(100,len(p))
    h=np.argmin(q)
    z=float(ini[12])*1000
    return dict(rise=lifts,first_gap=gap[0],min_gap=gap.min(),last_gap=gap[-1],
                min_tail=gap[-k:].min(),tail_k=k,first_z=z,end_z=root[-1,2],min_z=root[:,2].min(),
                max_z=root[:,2].max(),drop20=(z-root[min(19,len(p)-1),2]),
                qmin=q[h],qstep=h+1,peak=p[:,7].max(),step=len(p))


def run(root):
    assert digest(BASE/'timeout120.json')==COHORT
    a=json.loads((BASE/'timeout120.json').read_bytes())
    b=[v for v in a['rows'] if v['old']==4 and all(y['code']==4 for y in v['runs'])]
    assert len(b)==14 and set(x['initial'] for x in b)==set(IDS)
    z,receipt=collect(root)
    assert value(receipt)==a['source']['official']
    index=original(z)
    which={int(z['slotid'][j]):v['anon'] for j,v in index.items() if v['anon'] in IDS}
    assert len(which)==6 and len(set(which.values()))==6
    tape=torch.load(root/'case120ease/formala.pt',map_location='cpu',mmap=True,weights_only=True)
    assert digest(root/'case120ease/formala.pt')==a['source']['repeated']
    cols={(v['block'],v['seed']-v['block'],v['m']):v for v in tape['rows']}
    assert len(cols)==120
    rows=[]
    ref={}
    for j,s in enumerate(SEEDS):
        for i,(old,v,cert) in enumerate(batches(root,s,'policy')):
            assert value(cert)==a['source']['supplement'][8*j+i]
            sub=np.flatnonzero(np.isin(z['slotid'][j,i],list(which)))
            if not len(sub):continue
            obs=[v,cols[s,i,0],cols[s,i,4],cols[s,i,2]]
            outcomes=[v['code']]
            for u in obs[1:]:
                np.testing.assert_array_equal(z['slot'][j,i],u['slots'].numpy())
                outcomes.append(classify(u['y'].numpy()[:,1:],u['length'].numpy()))
            for t in sub:
                key=which[int(z['slotid'][j,i,t])]
                case=index.get((j,i,t),{}).get('number')
                base=v['start'][t]
                if key not in ref:ref[key]=base
                np.testing.assert_allclose(base,ref[key],rtol=0,atol=5.e-5)
                pair=[]
                for n,(src,codes) in enumerate(zip(obs,outcomes,strict=True)):
                    initial,p=extract(src,t,'ease' if n else 'policy')
                    np.testing.assert_allclose(initial,base,rtol=0,atol=2.e-5)
                    m=run_motion(p,initial)
                    assert (codes[t]!=4 or m['step']==375) and (codes[t]!=0 or m['qmin']<1)
                    pair.append(dict(code=codes[t],**m))
                rows.append(dict(case=case,initial=key,task=t//512,trial=len(rows)+1,
                                 old=z['a'][j,i,t,6],runs=pair))
    check={x['case']:x for x in rows if x['case'] is not None}
    for x in b:
        row=check[x['number']]
        assert row['old']==4 and row['initial']==x['initial']
        for y,p in zip(row['runs'][:3],x['runs'],strict=True):
            assert y['code']==4 and y['qmin']==p['motion']['min_goal'] and y['min_tail']==p['motion']['100']['min']
    assert len(rows)==np.isin(z['slotid'],list(which)).sum()
    return value(dict(groups=GROUPS,source=dict(pipeline=digest(Path(__file__)),cohort=COHORT),
                      rules=[LIMITS,DUR,TARGET],rows=rows))


if __name__=='__main__':
    torch.set_num_threads(2)
    a=run(Path(sys.argv[1]))
    with Path(sys.argv[2]).open('x') as f:
        json.dump(a,f,allow_nan=False,sort_keys=True,separators=(',',':'))
        f.write('\n')
    for key in IDS:
        q=[v for v in a['rows'] if v['initial']==key]
        print(key,len(q),[sum(r['runs'][i]['code']==0 for r in q) for i in range(4)])
        for c in (0,4):
            p=[r for v in q for r in v['runs'][:3] if r['code']==c]
            print(c,len(p),[sum(x['rise'][i]['mm']>=20 for x in p) for i in range(3)])
