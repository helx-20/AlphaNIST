"""Track the 11 trials where every passive arm dropped and triggered a force termination."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from release_path import setup,BASE,value,digest,SEEDS,batches,original,MODES,extract
from release_set import masks,gather
from force_start_pose import TAGS
from ease_check import unpack


def brief(p,x,b):
    u=x[:,12:15].astype(float)*1000
    g=np.linalg.norm(x[:,8:11].astype(float),axis=1)*1000
    k=min(24,len(x))
    return dict(step=len(x),flag=int(b),gap=np.linalg.norm(p[6:9])*1000,
                z=p[12].item()*1000,pair=x[:,7].max(),at=x[:k,7],path=u[:k,2],pdist=g[:k],
                z_min=u[:,2].min(),min_before=u[:k,2].min(),first_dx=np.linalg.norm(u[0,:2]-p[10:12].astype(float)*1000),
                last_height=u[-1,2],last_force=x[-1,7],later_peak=u[min(len(u)-1,24):,2].max())


def run(root,lab,src):
    data,z,g,board=setup(root,lab,src)
    tape=json.loads((BASE/'releaseSet120.json').read_text())
    assert digest(BASE/'releaseSet120.json')=='c3372a104c328e24335a90e62eba00c994eff4374f7ec948b4862418fdfdb54b'
    assert digest(BASE/'releasePath120.json')=='27fe5444be787a818f1847d1252972080f5b19b59442bd25893ad68bc4594962'
    old=json.loads((BASE/'releasePath120.json').read_text())
    a,proof=unpack(root,lab,'formal','a','0')
    assert old['source']==proof['source']
    aligned=torch.load(root/'case120ease/formala.pt',weights_only=True,mmap=True,map_location='cpu')
    pairs={(q['block'],q['seed']-q['block'],q['m']):q for q in aligned['rows']}
    orig=original(z)
    cases=[]
    archived=[]
    named={}
    for k,seed in enumerate(SEEDS):
        slots,tr=gather(data,k+1)
        sel=masks(tr)['force'].reshape(8,2560)
        assert np.array_equal(slots,z['slot'][k].ravel())
        for i,(f,row,log) in enumerate(batches(root,seed,'policy')):
            archived.append(log)
            assert np.array_equal(f['slots'],z['slot'][k,i])
            assert np.array_equal(f['outcome'],z['y'][k,i,:,6])
            for j in np.flatnonzero(sel[i]):
                loc=np.ravel_multi_index((k,i,j),(5,8,2560))
                slot=z['slotid'][k,i,j]
                idx=named.setdefault(slot,len(named)+1)
                b=orig.get((k,i,j))
                c=z['a'][k,i,j,6]
                assert (b is None)==(c==0)
                u=tr[i*2560+j]
                assert u[:,1].all() and z['tag'][k,i,j]==6
                res=[brief(*extract(row,j,'policy'),row['code'][j])]
                for t,m in enumerate((0,2,4)):
                    rec=brief(*extract(pairs[seed,i,m],j,'ease'),a['out'][loc,t])
                    assert rec['step']==a['step'][loc,t]
                    res.append(rec)
                arms={r[3]:r[6] for r in data if r[0]==k+1 and r[2]==i}
                control=[brief(*extract(q,j,'test'),1) for m in MODES for q in arms[m]]
                assert all(r['pair']>50 and r['step']==w for r,w in zip(control,u[:,3],strict=True))
                cases.append(dict(index=idx,id=(b['number'] if b else 0),type=(j//512),
                         reference=c,step=z['n'][k,i,j,6],arms=control,direct=res))
    assert archived==[r for r in json.loads((BASE/'caseReview119.json').read_text())['proof'] if r['mode']=='policy']
    assert (len(named),len(cases))==(4,11)
    assert [c['id'] for c in cases if c['id']]==tape['evaluation']['force']['fail_ids']
    assert np.bincount([c['reference'] for c in cases],minlength=5).tolist()==tape['evaluation']['force']['out']
    return value(dict(records=cases,source=proof['source'],set=digest(BASE/'releaseSet120.json'),
                      archives=digest(BASE/'releasePath120.json'),modes=['replay','new','half','again']))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(*map(Path,sys.argv[1:])),sort_keys=True,separators=(',',':'),allow_nan=False))
