"""Recompute grasp/approach distances only on recorded time-outs, keeping original and repeat evidence distinct."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from case_card import original,collect,SEEDS,distance,value
from case_original import classify
from case_check import batches
from release_path import extract
from ease_check import unpack,BASE
from pose_check import metrics
from case_pads import digest

LIMIT=375
GROUPS=('supplement','new','again')
CUTS=(10,25,50,100)


def spread(x):
    # Largest distance to the final root position. A return to the start is not "stationary".
    return float(np.linalg.norm(x-x[-1],axis=1).max())


def scan(p):
    assert p.shape==(LIMIT,21) and p.dtype==np.float32 and np.isfinite(p).all()
    t=metrics(p)
    q=distance(t)
    assert q.min()>=1 and p[:,7].max()<=50
    g=np.linalg.norm(p[:,8:11].astype(float),axis=1)*1000
    root=p[:,12:15].astype(float)*1000
    arm=p[:,18:21].astype(float)*1000
    ans=dict(min_goal=q.min(),near=int(q.argmin())+1,final=q[-1],
             first_gap=g[0],last_gap=g[-1],min_gap=g.min(),root_end=root[-1],peak=p[:,7].max(),
             grip_range=np.array([p[-100:,11].min(),p[-100:,11].max()])*1000,
             best_pose=t[int(q.argmin())].astype(float)*1000)
    for n in (25,100,200,375):
        z=g[-n:]
        goals=q[-n:]
        r=root[-n:]
        ans[str(n)]=dict(min=z.min(),max=z.max(),goal=goals.min(),arm=spread(arm[-n:]),
                         z_up=r[:,2].max()-r[:,2].min(),motion=spread(r),
                         near=[(z<=a).sum() for a in CUTS])
    return ans


def run(root,lab):
    z,receipt=collect(root)
    original_cases=original(z)
    triple,proof=unpack(root,lab,'formal','a','0')
    rep=json.loads((BASE/'ease120formal.json').read_bytes())
    assert value(proof)==rep['proof']
    tape=torch.load(root/'case120ease/formala.pt',map_location='cpu',mmap=True,weights_only=True)
    cols={(v['block'],v['seed']-v['block'],v['m']):v for v in tape['rows']}
    assert len(cols)==120
    selected=[]
    counts=np.zeros((3,5,5),int)
    proofs=[]
    for b,s in enumerate(SEEDS):
        for i,(old,v,cert) in enumerate(batches(root,s,'policy')):
            proofs.append(cert)
            u=z['slot'][b,i]
            np.testing.assert_array_equal(u,old['slots'])
            f=z['y'][b,i,:,6]
            n=z['n'][b,i,:,6]
            c=z['a'][b,i,:,6]
            np.testing.assert_array_equal(n,old['length'])
            np.testing.assert_array_equal(f,np.asarray(old['outcome'],bool))
            np.testing.assert_array_equal(c,classify(f,n))
            it=[v,cols[s,i,0],cols[s,i,4]]
            states=[(v['code'],v['n'],v['y'])]
            for a,r in enumerate(it[1:]):
                np.testing.assert_array_equal(u,r['slots'].numpy())
                y=r['y'].numpy()[:,1:]
                m=r['length'].numpy()
                code=classify(y,m)
                want=triple['out'].reshape(40,2560,3)[b*8+i,:,a*2]
                np.testing.assert_array_equal(code,np.where(want==5,1,want))
                states.append((code,m,y))
            for a,(k,_,_) in enumerate(states):
                np.add.at(counts[a],(c,k),1)
            mask=(c==4)|np.stack([t[0]==4 for t in states]).any(0)
            for j in np.flatnonzero(mask):
                meta=original_cases.get((b,i,j))
                entry=dict(bank=b+1,task=j//512,old=c[j],tag=z['tag'][b,i,j],
                           number=None if meta is None else meta['number'],
                           initial=None if meta is None else meta['anon'],runs=[])
                for a,(k,m,y) in enumerate(states):
                    info=dict(code=k[j],step=m[j],same=(m[j]==n[j] and np.array_equal(f[j],y[j])))
                    if k[j]==4:
                        assert m[j]==LIMIT
                        initial,p=extract(it[a],j,'policy' if a==0 else 'ease')
                        np.testing.assert_allclose(initial,it[0]['start'][j],atol=2.e-5,rtol=0.)
                        info['motion']=scan(p)
                    entry['runs'].append(info)
                selected.append(entry)
    assert len(proofs)==40 and (counts.sum((1,2))==102400).all() and (counts[:,4].sum(1)==47).all()
    assert counts[0,4].tolist()==[22,0,1,0,24]
    for a in range(3):
        assert sum(v['runs'][a]['code']==4 for v in selected)==counts[a,:,4].sum()
        assert all(v['runs'][a]['same'] for v in selected if v['old']==v['runs'][a]['code']==4)
    return value(dict(source=dict(official=receipt,supplement=proofs,repeated=proof['source'],
                                  pipeline=digest(Path(__file__))),groups=GROUPS,counts=counts,rows=selected))


if __name__=='__main__':
    torch.set_num_threads(2)
    a=run(*map(Path,sys.argv[1:3]))
    with Path(sys.argv[3]).open('x') as f:
        json.dump(a,f,allow_nan=False,sort_keys=True,separators=(',',':'))
        f.write('\n')
    for i,k in enumerate(a['groups']):
        print(k,a['counts'][i][4])
        for original_only in (True,False):
            v=[x['runs'][i]['motion'] for x in a['rows'] if x['runs'][i]['code']==4 and
               (not original_only or x['old']==4)]
            print('original' if original_only else 'all',len(v),
                  sum(x['min_goal']>=50 for x in v),sum(x['100']['motion']<=1 for x in v),
                  [sum(x['100']['min']>t for x in v) for t in CUTS])
