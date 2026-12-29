"""How often could a 2-8 step failure have supplied a shorter restart? Training logs only."""
from pathlib import Path
import sys,json
import numpy as np
import torch
from choice_age import RULES,BANK,WIDTH,checked,digest
from dense_exposure import failed_rows
from return_predict import ends

DETAIL=['starts','coin','success','unsafe1_8','unsafe9_32','unsafe33_350','timeout','steps',
        'unsafe_no_later','unsafe_same_step','coin_steps']
FIELDS=['unsafe','effective','offered','mature_write','has_mature_start','used_coin','played','played_coin']


def locate(v,clock,slot,ticks,width):
    src=(v['safety']==1)&(v['prior']==0)
    end=v['end'][src]
    when=end//width
    key=v['slot'][src]*(ticks+2)+when
    assert (np.diff(end)>0).all() and when.min(initial=0)>=0 and when.max(initial=0)<ticks
    # Sorted final action indices guarantee the lowest lane is first at each tie.
    ids,ix=np.unique(key,return_index=True)
    unsafe=v['length'][src][ix]
    # A reset at clock r was drawn as action r-1 finished, before writes at r-1.
    j=np.searchsorted(ids,slot*(ticks+2)+clock-2,side='right')-1
    live=(j>=0)&(np.r_[ids//(ticks+2),-1][j]==slot)
    j[~live]=-1
    idx=np.r_[unsafe,0][j]
    label=when[ix]*width+width-1-end[ix]%width
    return src,ix,ids,unsafe,j,idx,label


def tally(rows,reset,label,width,ticks,tasks,seed):
    assert ticks>350 and label.shape==(len(reset)-width,2)
    key=reset[:,0].astype(np.int64)
    clock=key//width
    assert np.array_equal(key[:width],np.arange(width)) and clock[-1]<=ticks
    slot=reset[:,1].astype(np.int64)
    assert (slot>=0).all() and (slot<len(tasks)).all()
    off=np.r_[np.zeros(width,dtype=np.int64),label[:,1]]
    v=failed_rows(rows,reset,off,nslot=len(tasks),width=width)
    src,ix,ids,age,j,n,uid=locate(v,clock,slot,ticks,width)
    coin=np.r_[np.zeros(width,bool),np.random.Generator(np.random.PCG64(seed+907000)).integers(
        0,2**32,size=len(label),dtype=np.uint32)<2**31]
    chosen=coin&(n>8)
    assert np.array_equal(off,np.where(chosen,n-8,0))
    assert np.array_equal(label[:,0],np.where(chosen,np.r_[uid,-1][j],-1)[width:])
    assert np.array_equal(v['length'][src][ix],age)
    finish=ends(key,width)
    pos=np.searchsorted(key,rows[:,1].astype(np.int64))
    assert np.array_equal(finish[pos],v['end']//width+1)
    y=np.zeros(len(key),np.int8)
    y[pos]=2-v['safety']
    started=(n>0)&(n<=8)&(clock<ticks)
    z0=np.flatnonzero(started)
    z=z0[clock[z0]<=ticks-350]
    assert not off[z].any() and (finish[z]>clock[z]).all()
    length=finish[z]-clock[z]
    assert (length<=350).all() and (length[y[z]==2]==350).all()
    marks=ids//(ticks+2)
    assert np.array_equal(marks[j[z0]],slot[z0])
    assert ((ids[j[z0]]%(ticks+2))+2<=clock[z0]).all()
    def bucket(a,s,keep):
        valid=keep&(a<=8)
        assert (a[valid]>=1).all()
        return np.bincount((a[valid]-1)*5+tasks[s[valid]],minlength=40).reshape(8,5)
    def writes(keep):
        return bucket(age,marks,keep)
    def unique(arr):
        return np.bincount(j[arr],minlength=len(age))>0
    count=[bucket(v['length'],v['slot'],src),writes(True),writes(unique(z0)),
           writes(ids%(ticks+2)<=ticks-352),writes(unique(z)),writes(unique(z0[coin[z0]])),
           bucket(n,slot,started),bucket(n,slot,started&coin)]
    x=np.stack(count,-1)
    for low,high in ((1,0),(2,1),(3,1),(4,3),(4,2),(5,2),(7,6)):
        assert (x[...,low]<=x[...,high]).all()
    _,first=np.unique(j[z],return_index=True)
    unsafe=y[z]==1
    vals=[None,coin[z],y[z]==0,unsafe&(length<=8),unsafe&(length>8)&(length<=32),
          unsafe&(length>32),y[z]==2,length,unsafe&(length<=n[z]),unsafe&(length==n[z]),
          coin[z]*length]
    code=(n[z]-1)*5+tasks[slot[z]]
    result={}
    for f,a in [('all',slice(None)),('first',first)]:
        def sums(v):
            return np.bincount(code[a],weights=None if v is None else v[a],minlength=40).reshape(8,5).astype(np.int64)
        r=np.stack([sums(u) for u in vals],-1)
        np.testing.assert_array_equal(r[...,0],r[...,2:7].sum(-1))
        assert (r[...,9]<=r[...,8]).all() and (r[...,8]<=r[...,3]).all()
        result[f]=r
    np.testing.assert_array_equal(result['first'][...,0],x[...,4])
    assert (result['first']<=result['all']).all()
    return x,result


def run(root,arm,n):
    assert arm in RULES and n in (36,4000)
    s0,base=RULES[arm]
    stem=arm.capitalize()+f'GrowplainS{s0}U{n}'
    meta=Path(stem+'.json')
    audit=json.loads(meta.read_bytes())
    assert audit['age']==base+n and audit['bank']==BANK and audit['stem']==stem
    ranks=[]
    for k,r in enumerate(audit['ranks']):
        seed=r['seed']
        assert seed==s0+k
        folder=root/stem
        rec=checked(folder/f'control-{seed}.pt',r['record'])
        proof=checked(folder/f'pool-{seed}.pt',r['tape'])['recovery']
        fail=checked(folder/f'coverage-control-{seed}.pt',r['coverage'])['rows'].numpy()
        x,z=tally(fail,rec['draw_summary']['resets'].numpy(),proof['rows'].numpy(),WIDTH,
                  n*32,rec['slots']['cells'].numpy()%5,seed)
        h=r['recovery']
        np.testing.assert_array_equal(x[...,6].sum(0),h['starts'][1])
        assert x[...,1].sum()<=h['slots_written'] and x[...,0].sum()<=h['events']
        assert (z['all'][...,7].sum(0)<=np.asarray(h['per_group'])[1,:,0]).all()
        ranks.append(dict(seed=seed,offers=x.tolist(),**{i:y.tolist() for i,y in z.items()}))
    assert len(ranks)==2
    return dict(arm=arm,n=n,fields=FIELDS,detail=DETAIL,trials=meta.name,sha=digest(meta),ranks=ranks)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])),indent=2,allow_nan=False))
