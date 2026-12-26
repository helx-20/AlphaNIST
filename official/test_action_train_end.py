"""Synthetic chronological tests and actual short receipts, without opening training-side tensors."""
from pathlib import Path
import json
import numpy as np
from action_train_end import W,ARMS,FIELDS,TALLY,endpoints,flags,sums,check_sum,verify


def reject(fn,*args):
    try:
        fn(*args)
    except AssertionError:
        return
    raise AssertionError('accepted a damaged case')


def ending():
    # Order is [tick of birth, lane]. Start four pairs on different original resets.
    t=np.array([8,24,32,40])
    i=np.arange(4)
    j=i+4
    birth=np.array([0,16,24,32])
    root=birth*W+i
    source_slot=np.array([0,1,2,3])
    hand=t*W+j
    last_a=(t+np.array([2,8,32,24]))*W+i
    last_b=(t+np.array([26,9,32,25]))*W+j
    at=np.unique(np.r_[np.arange(W),root,hand,last_a,last_b[:-1]]).astype(np.int64)
    slots=np.zeros_like(at)
    slots[np.searchsorted(at,root)]=source_slot
    moves=np.zeros((4,11),np.int32)
    moves[:,:9]=np.c_[t,i,j,np.zeros(4),root,source_slot,np.zeros(4),t-birth,
                      np.ones(4,np.float32).view(np.int32)]
    bad=np.array([[last_a[0]-W,root[0],0,1,.5,0,0],
                  [last_b[1]-W,root[1],1,0,.5,0,0],
                  [last_b[2]-W,root[2],2,1,.5,0,0],
                  [last_a[3]-W,root[3],3,1,.5,0,0]])
    def apply(p=bad,m=moves):
        return endpoints(at,m,p,64,slots,np.arange(5))
    u,a,b,x,y,k=apply()
    assert u.tolist()==t.tolist() and k.tolist()==source_slot.tolist()
    assert x.tolist()==[1,0,0,1] and y.tolist()==[0,2,1,-1]
    assert a.tolist()==[2,8,32,24] and b.tolist()==[26,9,32,24]
    z=flags(u,a,b,x,y,64)
    assert z['different_closed'].tolist()==[False,False,True,False]
    assert z['closed1'].tolist()==[True,True,False,True]
    assert z['decided_rows'].sum()==16 and z['different_final'].sum()==3
    assert z['full'].sum()==0 and z['cross_block'].sum()==0
    for col,val in ((0,-1),(1,5),(2,3),(3,2),(4,.45)):
        v=bad.copy()
        v[0,col]=val
        reject(apply,v)
    reject(apply,np.vstack((bad,bad[0])))
    for col in (0,1,2,4,5,6,7,8):
        v=moves.copy()
        v[0,col]+=1 if col!=8 else 2**24
        reject(apply,bad,v)


def groups():
    # Final 350-step margin includes the equality. A mismatch on a final reset is observed.
    t=np.array([8,16,24,32,40,48,56,64])
    a=np.array([1,8,9,32,25,16,10,32])
    b=np.array([2,20,9,35,24,16,11,30])
    x=np.array([1,1,0,1,0,1,0,1])
    y=np.array([0,0,2,1,1,2,0,0])
    z=flags(t,a,b,x,y,406)
    g=sums(z,slice(None))
    assert g['full']==7 and g['visible']==1 and g['full_flips']==4
    assert g['one_open']==2 and g['two_open']==1
    assert g['prefix_flip']==2 and g['late_flip']==2
    assert g['cross_block']==2 and g['decided_rows']==19
    row=dict.fromkeys((*FIELDS,*TALLY),0)
    row.update(g)
    row['prefix_zero']=g['source_steps']+g['copy_steps']
    row.update(squared_difference=2,absolute_difference=2,absolute_bonus=4*19,bonus_squared=16*19)
    check_sum(row,True)
    for k in ('pairs','visible','decided_rows','one_open','partial_decided','bonus_squared','prefix_zero'):
        reject(check_sum,{**row,k:row[k]+1},True)
    reject(check_sum,row,False)


def pilots():
    for tag in ARMS:
        f=Path(__file__).with_name('Renew'+tag.capitalize()+'S74U36.json')
        r=json.loads(f.read_bytes())
        assert verify(r,tag,74,36)==72
        reject(verify,r,tag,74,4000)
        reject(verify,r,tag,76,36)
        reject(verify,{**r,'entropy_off':1},tag,74,36)
        reject(verify,{**r,'solver_faults':1},tag,74,36)
        reject(verify,{**r,'parent':'x'},tag,74,36)
        reject(verify,{**r,'pairing':r['pairing'][::-1]},tag,74,36)
        r['pairing'][1]['contrast']['tag']='bad'
        reject(verify,r,tag,74,36)


if __name__=='__main__':
    ending()
    groups()
    pilots()
    print('first endings, final reset, partial pairs, row counts and four pilot receipts passed')
