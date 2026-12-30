"""CPU tests. Stopped trajectories are indexed by the first trigger only."""
import numpy as np
import torch
from case_original import FLAGS,MODEL,win,status,classify
from case_check import validate,require_same,KEY,INITIAL,COLS,AUX,EVAL,PREVIOUS,COLLECTOR


def refused(fn,*a):
    try:
        fn(*a)
    except (AssertionError,ValueError):
        return
    raise AssertionError('invalid data accepted')


def toy(m):
    N=2560
    n=np.ones(N,int)
    y=np.zeros((N,5),int)
    if m=='policy':
        n[:2]=[375,3]
        y[0,4]=1
        y[1:4,3]=1
        y[4:,1]=1
    x=np.zeros((n.sum(),len(COLS)),np.float32)
    a=np.zeros((n.sum(),len(AUX)),np.float32)
    end=n.cumsum()-1
    x[:,2]=.01
    x[end[y[:,3]>0],2]=0
    x[end[y[:,1]>0],7]=51.
    a[:,14]=1 if m=='open' else -1
    x[end[5],7]=50
    x[end[5],12]=-.03
    y[5,1]=0
    y[5,2]=1
    a[end[6],1]=-1.001
    y[6,0]=1
    q=torch.zeros((N,len(INITIAL)))
    row=dict(seed=8741,model='other' if m=='policy' else 'no_policy',flags=FLAGS,sha=MODEL,control=m,
             start_xy_z_tilt=[[0.,0.,0.]]*N,length=n.tolist(),outcome=y.tolist(),factor=.9 if m=='policy' else None)
    v=dict(row=row,seed=8741,model=MODEL,source=EVAL,collector=COLLECTOR,prior=PREVIOUS,cols=list(COLS),
           mode=m,init_schema=list(INITIAL),aux_schema=list(AUX),frames=torch.from_numpy(x),
           aux=torch.from_numpy(a),initial=q,limits=torch.arange(1,8).float().expand(N,7).clone())
    w=validate(v,row,m)
    assert w['limit'].shape==(N,7)
    np.testing.assert_array_equal(w['limit'],v['limits'].numpy())
    assert w['e'].tolist()==end.tolist() and len(w['x'])==int(n.sum())
    for rec,idx in ((x,(end[5],12)),(a,(end[6],1))):
        t=rec[idx]
        rec[idx]=0
        refused(validate,v,row,m)
        rec[idx]=t
    if m=='policy':
        x[10,7]=51.
        refused(validate,v,row,m)
        x[10,7]=0.
    else:
        for j in [7,14]:
            tmp=a[0,j]
            a[0,j]=.2
            refused(validate,v,row,m)
            a[0,j]=tmp
    assert validate(v,row,m)['n'][0]==n[0]
    for k in ('model','source','collector','prior','mode','cols','aux_schema','init_schema'):
        refused(validate,dict(v,**{k:'wrong'}),row,m)


def types():
    y=np.array([[0,1,0,1,0],[0,0,0,1,1],[0,0,0,0,1],[1,0,0,1,0],[0,0,1,1,0]],bool)
    n=np.array([1,375,375,12,12])
    assert classify(y,n).tolist()==[1,0,4,3,2]
    refused(classify,y,np.array([1,376,375,12,12]))
    refused(classify,np.zeros_like(y),n)
    assert win(np.array([[0,0,0],[.0025,0,0],[0,.001,0],[0,0,.025]],np.float32)).tolist()==[1,0,0,0]


def masking():
    shape=(2,1,2560)
    ids=np.broadcast_to(np.arange(2560),shape).copy()+np.arange(2)[:,None,None]*8192
    ids[0,0,7]=0
    a=np.zeros((*shape,14),np.int8)
    a[0,0,:4,:]=1
    a[0,0,1,0]=0
    a[0,0,2,7]=0
    y=np.zeros((*shape,14,5),bool)
    y[...,3]=a==0
    y[...,1]=a==1
    z=dict(a=a,n=np.ones_like(a),slotid=ids,p=np.zeros((*shape,3)),y=y,tag=ids%7,out=np.zeros(shape,bool))
    s=status(z,6)
    d=s['total']
    assert [d[k] for k in ('n','other_try_same_A','other_model_same_noise_only','opposite_noise_only','no_success')]==[4,1,1,1,1]
    assert s['all_first']['n']==1 and d['no_success_slots']==1 and d['same_lane_any_win']==2


if __name__=='__main__':
    torch.set_num_threads(1)
    types()
    masking()
    for mode in ('open','close','policy'):
        toy(mode)
    print('OK terminal tags, initial criteria, held-out slot crossing and three replay modes')
