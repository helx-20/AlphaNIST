"""Independent geometry and fake event tables, including simultaneous success and safety."""
from pathlib import Path
import sys
import torch
import numpy as np
from case_pads import solve,geometry
from nudge_check import pack,which
from nudge_design import REPS,VAR
from nudge_replay import MODES


def test(ref,lab):
    u,_=geometry(lab)
    s=ref['states'].numpy()
    assert len(s)==len(VAR)
    h,r,tip=solve(s[0],u)
    maxerr=0.
    for i,(axis,d) in enumerate(VAR):
        y,q,pad=solve(s[i],u)
        v=np.array([0,0,d]) if axis=='z' else r[:,:,0 if axis=='x' else 1]*d
        for (a,b,_),(x,w,_) in zip(tip,pad):
            maxerr=max(maxerr,float(np.linalg.norm(x-a-v,axis=1).max()))
            np.testing.assert_allclose(b,w,atol=.000001,rtol=0)
        assert np.array_equal(s[i,:,:13],s[0,:,:13]) and np.array_equal(s[i,:,20:],s[0,:,20:])
    assert maxerr<.001
    np.testing.assert_array_equal(s[-1],s[0])
    print('max pad translation error in mm',maxerr)
    ix=ref['ix'].numpy()
    sel=ref['lane'].numpy()[np.argsort(ix,kind='stable')]
    phases=['pilot','formal']
    for phase in phases:
        rows=[]
        for i in which(phase):
            for m in MODES:
                n=2560
                flag=np.zeros((n,6),bool)
                length=np.full(n,24)
                frame=np.zeros((n,21),np.float32)
                for j in range(50):
                    k=sel[j*REPS:(j+1)*REPS]
                    t=(i+j+int(m=='close'))%(REPS+1)
                    flag[k[:t],2]=True
                    flag[k,4]=True
                    length[k[:t]]=1
                    frame[k[:t],7]=50.1
                    frame[k[t:],7]=50.
                rows.append(dict(flags=flag,x=frame,b=np.arange(n),n=length,p=np.zeros((n,13))))
        total=pack(ref,rows,sel,dict(phase=phase))
        for j,k in enumerate(ref['names']):
            for a in total['cases'][k]['rows']:
                t=a['row']+j
                lost=t%9+(t+1)%9
                assert a['success']==a['safe']==16-lost and a['first_force']==lost
                assert a['mask']==[20]*(t%9)+[16]*(8-t%9)+[20]*((t+1)%9)+[16]*(8-(t+1)%9)
        print(phase,'OK',50*len(which(phase))*REPS*2)


if __name__=='__main__':
    test(torch.load(Path(sys.argv[1])/'case120nudge'/'designa.pt',weights_only=True,map_location='cpu'),Path(sys.argv[2]))
