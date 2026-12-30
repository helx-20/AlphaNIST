"""Separate within-command, cross-lane disagreement from repeated same-lane disagreement."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from case_pads import digest
from case_card import value
from switch_check import SCAN,DESIGN


def read(root):
    home=Path(__file__).resolve().parent
    a=home/'switch120formal.json'
    src=json.loads(a.read_bytes())
    q=src['proof']
    folder=root/'case120switch'
    p,f=folder/'designa.pt',folder/'formala.pt'
    assert q['source']==digest(f) and q['collector']==SCAN and digest(p)==DESIGN==q['design']
    d=torch.load(p,map_location='cpu',weights_only=True)
    r=torch.load(f,map_location='cpu',weights_only=True,mmap=True)
    assert r['collector']==SCAN and r['phase']=='formal' and len(r['rows'])==78
    ids=d['groups'].numpy()
    active=d['active'].numpy()
    lanes=d['lanes'].numpy()
    recap=[None]*64
    for j in range(6):
        a0,b0=[r['rows'][j*13+h] for h in [0,12]]
        assert a0['mode']=='same' and b0['mode']=='again'
        for i in np.flatnonzero(active[:,j]):
            k=ids[i,j]
            item=src['rows'][k]
            use=lanes[i]
            def get(t,field):
                return t[field][use].numpy().astype(float)
            start=get(a0,'start')
            qpos=get(a0,'q')
            command=get(a0,'aux')[:,7:]
            tmp=get(b0,'start')
            assert np.array_equal(qpos,get(b0,'q')) and np.array_equal(command,get(b0,'aux')[:,7:])
            for u in (qpos,command):
                np.testing.assert_array_equal(u,np.repeat(u[[0]],8,axis=0))
            np.testing.assert_array_equal(qpos[0],d['states'][0,k,13:22].numpy())
            np.testing.assert_array_equal(command[0],d['actions'][k].numpy())
            assert np.array_equal(start[:,[0,1,2,*range(6,13)]],tmp[:,[0,1,2,*range(6,13)]])
            force=np.stack([get(t,'post')[:,7] for t in (a0,b0)])
            np.testing.assert_array_equal(force,np.array(item['N'])[[0,-1]])
            flag=force>50
            A=flag[0]
            B=flag[1]
            same=int((A!=B).sum())
            d1=flag.sum(1)
            diff=int((A[:,None]!=B).sum()-same)
            assert diff==sum(A[x]!=B[y] for x in range(8) for y in range(8) if x!=y)
            size=np.ptp(start,axis=0)
            def far(s):
                return np.sqrt(((s[None]-s[:,None])**2).sum(2)).max()*1000
            assert recap[k] is None
            recap[k]=dict(key=item['key'],kind=item['kind'],case=item['trial'],task=item['task'],
                xyz_mm=far(start[:,:3]),grip_mm=far(start[:,6:9]),obj_mm=far(start[:,10:13]),
                angle_delta=size[3:6].max(),repeat_angle=np.abs(start[:,3:6]-tmp[:,3:6]).max(),
                repeat=same,shift=diff,per=d1,range_N=np.ptp(force,axis=1),force=force,
                high_low=(force.max(1)>60)&(force.min(1)<40))
    assert all(recap)
    out={}
    for g,v in src['groups'].items():
        items=[w for w in recap if w['kind']==g]
        def get(k):
            return np.stack([w[k] for w in items])
        N=len(items)
        assert N==v['n']
        assert np.array_equal(get('per').sum(0),np.sum(
            [np.array(w['force'])[[0,-1]] for w in src['rows'] if w['kind']==g],axis=0))
        splits=(get('per')>0)&(get('per')<8)
        out[g]=dict(n=N,trials=[8*N,56*N],repeat=get('repeat').sum(),shift=get('shift').sum(),
                    split=splits.sum(0),both_split=splits.all(1).sum(),wide=get('high_low').sum(0),
                    max_grip_mm=get('grip_mm').max(),max_obj_mm=get('obj_mm').max(),max_rel_mm=get('xyz_mm').max(),
                    max_angle=get('angle_delta').max(),max_rep_angle=get('repeat_angle').max(),
                    always_fail=(get('per')==8).all(1).sum(),never_fail=(get('per')==0).all(1).sum())
    return value(dict(proof=[digest(a),digest(p),digest(f)],rows=recap,groups=out))


if __name__=='__main__':
    result=read(Path(sys.argv[1]))
    with Path(sys.argv[2]).open('x') as f:
        json.dump(result,f,sort_keys=True,allow_nan=False)
    for name,data in result['groups'].items():
        print(name,data)
