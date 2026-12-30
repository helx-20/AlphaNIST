"""Training-only accounting. Work per card and draw version before any combination over time."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from dense_bag import tally,signature
from force_pick import collect,labels,BANK,CELL_SHA
from dense_exposure import WIDTH,FIELDS,PARENT,digest,checked,SLOTS
from force_start_pose import xyz,XY,TILT
from fresh_mass import check_law
from return_predict import ends

TICKS=128000
TAGS={'A':'Stepwise','D':'Deepbag','P':'Search'}
SPLITS=(80,82,84,86)
N=SLOTS
TERMS=['fail','safety','fail1','timeout','terminal_weight','terminal_square','weight_first_safety',
       'force1_low','force1_high','weight_force1_low','weight_force1_high',
       'square_force1_low','square_force1_high']
FIELDS_START=['draw','steps','finish','start_mass','acted']
COLS=FIELDS_START+TERMS


def origin(root):
    folder=root/'target20/search'
    a,c,x=collect(folder,80)
    b,d,y=collect(folder,84)
    assert a['actor']==b['previous'] and np.array_equal(c,d) and signature(c)==CELL_SHA
    z=x+y
    assert labels(z).sum(0).tolist()==[38519,75351,406415,413762,45568]
    n,f=z[:,1:3].T
    assert n.min()>=2 and (n==f).sum()==73 and (z[:,5]==n).sum()==8
    m=tally(c%5,n,f,7)
    data=checked(root/'target20/pool62/shared.pt',BANK)
    np.testing.assert_array_equal(data['cells'].numpy(),c)
    r,h,t=xyz(data['state'].numpy(),c)
    goal=(r<XY)&(h<.001)&(t<TILT)
    return c,z,m,goal


def extreme(u,s,weight,totals,nslot=N):
    """Min and max sum of the unknown true contacts among observed first safety rows.
    Pick exactly the recorded contacts per slot. Include zero prices for the other arm."""
    assert s.dtype.kind in 'iu' and weight.shape==s.shape==u.shape
    assert np.isfinite(weight).all() and (weight>=0).all()
    assert (s>=0).all() and (s<nslot).all() and totals.shape==(nslot,)
    p=np.bincount(s,minlength=nslot)
    assert ((totals>=0)&(totals<=p)).all()
    pay=weight*u
    order=np.lexsort((pay,s))
    slot=s[order]
    k=np.arange(len(s))-(np.cumsum(p)-p)[slot]
    lo=k<totals[slot]
    hi=k>=p[slot]-totals[slot]
    sums=lambda mask:np.bincount(slot[mask],pay[order[mask]],minlength=nslot)
    low,high=sums(lo),sums(hi)
    assert (low<=high+1.e-9).all()
    return low,high


def observed(rows,data,prior,z,done,law,p):
    count=len(p)
    last=(done>=0)
    key,slot=data.T
    t=key//WIDTH
    dur=np.where(last,done,TICKS)-t
    assert (dur>=0).all() and (dur+prior<=350).all() and (dur[last]>0).all()
    assert dur.sum()==WIDTH*TICKS
    for value,field in ((dur,0),(last,1)):
        np.testing.assert_array_equal(np.bincount(slot,value,minlength=count),z[:,field])
    left=rows[:,:4].astype(np.int64)
    assert np.array_equal(left,rows[:,:4])
    end,origin,s,safe=left.T
    assert (np.diff(end)>0).all() and np.isin(safe,[0,1]).all()
    k=np.searchsorted(key,origin)
    np.testing.assert_array_equal(key[k],origin)
    assert len(np.unique(k))==len(k) and (last[k]).all()
    assert np.array_equal(slot[k],s) and np.array_equal(end,origin+(dur[k]-1)*WIDTH)
    assert (dur[k][safe==0]+prior[k][safe==0]==350).all()
    assert np.isfinite(rows).all() and (rows[:,4:6]>0).all()
    mass=p[slot]/law[(t>TICKS//2).astype(np.int8),slot]
    np.testing.assert_allclose(rows[:,4],mass[k],rtol=2.e-6,atol=2.e-8)
    assert np.array_equal(np.bincount(s,minlength=count),z[:,2])
    assert np.array_equal(np.bincount(s,safe,minlength=count),z[:,3])
    assert np.array_equal(np.bincount(s,(dur[k]<=5),minlength=count),z[:,7])
    one=(dur[k]==1)&(safe==1)
    assert (np.bincount(s[one],minlength=count)>=z[:,5]).all()
    assert (np.bincount(s,(dur[k]<=5)&(safe==1),minlength=count)>=z[:,6]).all()
    wt=rows[:,5]
    stored=prior>0
    fslot=s[one]
    fw=wt[one]
    result=[]
    for read in (False,True):
        use=stored==read
        hit=use[k]
        idx=slot[use]
        add=lambda a: np.bincount(idx,a[use],minlength=count)
        in_scope=hit[one]
        price=lambda a:np.bincount(s,a*hit,minlength=count)
        values=[np.bincount(idx,minlength=count),add(dur),add(last),add(mass*last),add(dur>0),
                price(np.ones(len(s))),price(safe),price(one),price(1-safe),price(wt),price(wt*wt),price(wt*one)]
        for val in (np.ones(len(fslot)),fw,fw*fw):
            values.extend(extreme(in_scope,fslot,val,z[:,5],count))
        assert len(values)==len(COLS)
        result.extend(values)
    q=np.stack(result).reshape(2,len(COLS),count)
    assert np.array_equal(q[0,COLS.index('force1_low')]+q[1,COLS.index('force1_high')],z[:,5])
    assert np.array_equal(q[0,COLS.index('force1_high')]+q[1,COLS.index('force1_low')],z[:,5])
    # For all draws the bounds should not pay for either side of the partition separately.
    both=[z[:,5],z[:,5]]
    for val in (fw,fw*fw):
        both.extend(extreme(np.ones(len(fslot),bool),fslot,val,z[:,5],count))
    return q,np.stack(both)


def rank(folder,r,c,p,tag):
    seed=r['seed']
    a=checked(folder/f'control-{seed}.pt',r['record'])
    v=checked(folder/f'coverage-control-{seed}.pt',r['coverage'])
    assert a['seed']==seed and a['bank']==BANK and a['ticks']==v['ticks']==TICKS
    assert list(v['fields'])==FIELDS and v['loss'] and v['n']==WIDTH
    assert np.array_equal(a['slots']['cells'].numpy(),c)
    counts=a['slots']['counts'].numpy()
    z=counts[1].astype(np.int64)
    assert not counts[[0,2]].any()
    # Dynamic retries may time out after 2 or 4 actions. The historical check
    # short - early <= safety - contact only applies to from-start episodes.
    _,completed,fail,safe,contact,head,early,short=z.T
    assert ((head<=early)&(early<=contact)&(contact<=safe)&(safe<=fail)&(fail<=completed)).all()
    assert ((early<=short)&(short-early<=fail-contact)).all()
    assert z[:,1].sum()==r['completed'] and z[:,2].sum()==r['raw_failures']
    np.testing.assert_allclose(a['p'].numpy(),p,atol=1.e-13,rtol=0)
    b=a['draw_summary']
    key=b['resets'].numpy().astype(np.int64)
    assert len(key)==WIDTH+r['completed'] and b['after']==[TICKS//2,TICKS]
    assert np.array_equal(key[:WIDTH,0],np.arange(WIDTH))
    law=b['versions'].numpy()
    check_law(key[:,0]//WIDTH,key[:,1],law,b['per_version'].numpy(),b['reset_offset'],TICKS//2,TICKS)
    offset=np.zeros(len(key),np.int64)
    if tag=='A':
        tape=checked(folder/f'pool-{seed}.pt',r['tape'])
        assert tape['seed']==seed and tape['bank']==BANK
        ids=tape['recovery']['rows'].numpy()
        assert ids.shape==(len(key)-WIDTH,4)
        offset[WIDTH:]=ids[:,1]
        assert ((offset>=0)&(offset<=348)).all()
        assert np.array_equal(ids[:,0]>=0,offset[WIDTH:]>0)
    else:
        assert 'recovery' not in r
    done=ends(key[:,0],WIDTH)
    q,both=observed(v['rows'].numpy(),key,offset,z,done,law,p)
    if tag=='A':
        assert q[1,COLS.index('acted')].sum()==r['recovery']['played']
    return q,both


def window(root,tag,seed,prev,c,m):
    name=TAGS[tag]+f'GrowplainS{seed}U4000'
    src=Path(name+'.json')
    d=json.loads(src.read_bytes())
    assert d['parent']==prev and d['bank']==BANK and d['entropy_on']==4000 and not d['entropy_off']
    assert d['solver_faults']==0 and d['age']==88000+2000*(seed-80)
    assert d['total']['steps']==2*TICKS*WIDTH and [r['seed'] for r in d['ranks']]==[seed,seed+1]
    mm=m if tag!='P' else np.ones(len(m),int)
    task=c%5
    p=.2*mm/np.bincount(task,mm)[task]
    res=0
    bounds=0
    for r in d['ranks']:
        u,v=rank(root/'target20/search'/name,r,c,p,tag)
        res+=u
        bounds+=v
    return d['model']['sha'],digest(src),res,bounds,p


def record(root,folder,tag,through=86):
    assert tag in TAGS and through in SPLITS
    c,h,m,goal=origin(root)
    prev=PARENT
    for seed in SPLITS:
        f=folder/f'{tag}{seed}.npz'
        prev,proof,res,bounds,p=window(root,tag,seed,prev,c,m)
        with f.open('xb') as out:
            np.savez(out,c=c,h=h,m=m,goal=goal,proof=proof,stats=res,bounds=bounds,p=p,fields=np.asarray(COLS))
        print(tag,seed,proof[:9],int(res[:,1,:].sum()),int(res[:,2,:].sum()),int(res[:,5,:].sum()),
              int(res[1,5,:].sum()),flush=True)
        if through==seed:
            break


if __name__=='__main__':
    torch.set_num_threads(2)
    root,folder,tag,through=sys.argv[1:]
    record(Path(root),Path(folder),tag,int(through))
