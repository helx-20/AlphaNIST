"""Associate reset checks with independent training history. Only anonymous summaries leave the host."""
from pathlib import Path
import sys,json,hashlib
import torch
import numpy as np
from case_train_check import read,describe,digest,COLS,INITIAL,xyz


def inspect(root,base):
    data,cert,b=read(root,'formal','b')
    diagnostic=describe(data,cert,'formal')
    d=base/'caseMech119formal.json'
    h=base/'caseTrain119exposure.json'
    z=base/'caseLedger119all.json'
    orig=json.loads(h.read_bytes())
    table=json.loads(z.read_bytes())
    assert digest(z)==orig['source'] and diagnostic==json.loads(d.read_bytes())
    c=b['cells'].numpy()
    states=b['state'].numpy()
    r,a,t=xyz(states,c)
    flags=np.stack([q['y'] for q in data],1)
    byte=np.packbits(flags[:,:,2],axis=1,bitorder='little').ravel()
    assert hashlib.sha256(byte.tobytes()).hexdigest()==orig['mechanical']==table['mechanical']
    argsort={i:'T%02d'%(j+1) for j,i in enumerate(np.flatnonzero(byte))}
    x=np.where((byte>0)|flags[:,:,1].any(1))[0]
    rows={}
    for i in x:
        entry=argsort.get(i,'V%02d'%(1+sum(j.startswith('V') for j in rows)))
        if i in argsort:
            q=orig['rows'][entry]
            assert (q['mask'],q['task'],q['tag'])==(byte[i],c[i]%5,c[i]//5)
        start=np.stack([q['start'][i] for q in data]).astype(float)
        post=np.stack([q['post'][i] for q in data]).astype(float)
        vel=np.stack([q['aux'][i,:7] for q in data]).astype(float)
        force=post[:,COLS.index('pair_force')]
        assert np.array_equal(force>50,flags[i,:,2])
        assert np.array_equal(np.max(np.abs(vel),axis=1)>1,flags[i,:,1])
        lane=[int(v['lane'][i]) for v in data]
        s=start[0]
        span=lambda v:[float(v.min()),float(v.max())]
        focus=dict(task=int(c[i]%5),tag=int(c[i]//5),mask=int(byte[i]),new_lane=lane[0]!=lane[2],
                   xy_mm=float(np.linalg.norm(s[:2])*1000),z_mm=float(s[2]*1000),tilt=float(np.abs(s[3:5]).sum()),
                   yaw=float(s[5]),grip_mm=float(np.linalg.norm(s[6:9])*1000),open_mm=float(2000*s[9]),
                   speed0=float(np.max(np.abs(states[i,22:29]/data[0]['limit'][i]))),
                   obj_speed=float(np.linalg.norm(states[i,66:69])),obj_angular=float(np.linalg.norm(states[i,69:72])),
                   force=force.tolist(),ratio=np.max(np.abs(vel),axis=1).tolist(),joint=(1+np.abs(vel).argmax(1)).tolist(),
                   reached=flags[i,:,4].tolist(),post_z_mm=span(1000*post[:,2]),post_xy_mm=span(1000*np.linalg.norm(post[:,:2],axis=1)))
        rows[entry]=focus
    checks=[]
    for q in data:
        s=q['start'].astype(float)
        delta=np.abs(np.linalg.norm(s[:,:2],axis=1)-r)
        checks.append([float(v.max()) for v in (delta,delta-r*5e-5,np.abs(s[:,2]-a),np.abs(s[:,10:]-states[:,59:62]))])
    return dict(inputs=[digest(k) for k in (h,d,z)],position_checks=checks,rows=rows)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(inspect(Path(sys.argv[1]),Path(__file__).resolve().parent),allow_nan=False,sort_keys=True))
