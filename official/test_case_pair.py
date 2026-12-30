"""Perturb the pilot records without touching their archives. Test list alignment and first-event censoring."""
from pathlib import Path
import numpy as np
import torch,sys
import case_motion_check as cm
import case_lift_check as cl
from case_lift_pairs import transitions
from case_motion_rows import population,boundary
from case_pads import geometry


def require(f,vector):
    try:
        f(vector)
    except (AssertionError,ValueError):
        return
    raise RuntimeError('accepted a substituted field')


def pilot(root,lab,mode,ver):
    assert mode in ('motion','lift')
    mod=cm if mode=='motion' else cl
    obj=torch.load(root/('case119'+mode)/('pilot'+ver+'.pt'),mmap=True,weights_only=True,map_location='cpu')
    ge,_=geometry(lab)
    k,_,b,plans=next(iter(mod.lists(root,'pilot')))
    s,c=b['state'].numpy(),b['cells'].numpy()
    order,i,slots,use=plans[0]
    n=0
    for row,arm in zip(obj['rows'],mod.ARMS):
        def check(x):
            return mod.validate(x,k,order,i,mod.MODES[0],arm,s,c,slots,use,ge)
        check(row)
        def swap(key,where,what):
            r=dict(row)
            r[key]=row[key].clone()
            r[key][where]=what
            require(check,r)
        for key,at,v in [('slot',0,-1),('used',0,not row['used'][0]),('start',(0,12),77.),
                         ('start',(2,8),99.),('start',(1,9),.9),('limit',(0,1),0.),
                         ('q',(4,4),12.),('q',(6,8),2.)]:
            swap(key,at,v)
            n+=1
        for col in range(6):
            swap('y',(0,col),not row['y'][0,col])
            n+=1
        if mode=='motion':
            idx=int((row['length']>1).nonzero()[0,0])
            pre=int(row['length'][:idx].sum())
            swap('path',(pre,7),88.)
            swap('path',(pre,12),-.01)
            swap('speed',pre,1.1)
            swap('length',0,0)
        else:
            swap('post',(0,7),float('nan'))
            swap('aux',(1,7),.01)
            swap('aux',(1,14),-1.)
            swap('aux',(0,0),1.5 if not row['y'][0,1] else 0.)
        n+=4
    return n


def algebra():
    flags=np.asarray([[(i&v)>0 for v in (4,2,1)] for i in range(8)])
    assert transitions(flags,np.zeros_like(flags))['bin']==[1]*8
    q=np.asarray([[(i&v)>0 for v in (1,2,4,8)] for i in range(16)])
    a,b=population(dict(oob=q,side=np.zeros((16,4,6)),all_flags=np.zeros((16,4,6)),outside=q))
    assert a['bins'].tolist()==[1]*16 and b.tolist()==list(range(16))
    limits=np.array([[0.,-.675,-.05],[1.,.675,1.]],dtype=np.float32)
    assert not boundary(limits).any()
    worse=np.nextafter(limits,np.asarray([[-1],[2]],np.float32))
    assert boundary(worse).tolist()==[[True]*3+[False]*3,[False]*3+[True]*3]


if __name__=='__main__':
    torch.set_num_threads(2)
    algebra()
    print('rejected',pilot(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:]))
