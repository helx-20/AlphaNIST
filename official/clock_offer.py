"""Training-only replay ledger at the age of the original unsafe termination."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from choice_age import RULES,BANK,WIDTH,checked,eligible,digest,windows

ENDS=[32,39,64,350]
FIELDS=['offers','success','unsafe_1_8','unsafe_9_plus','timeout','steps','enters_late',
        'late_steps','unsafe_old_1_32','unsafe_old_33_plus','reaches_origin','unsafe_1_4','unsafe_5_8']
KINDS=['all','first']


def count(origin,replay,task,length,y,first):
    """origin is one-based unsafe step, whether or not the archive was actually drawn."""
    assert np.all((9<=origin)&(origin<=350)) and np.isin(y,[0,1,2]).all()
    assert np.isin(task,range(5)).all() and replay.dtype==first.dtype==bool
    before=np.where(replay,origin-8,0)
    after=before+length
    assert (length>=1).all() and after.max(initial=0)<=350 and (after[y==2]==350).all()
    late=np.maximum(0,after-np.maximum(32,before))
    assert np.array_equal(late,np.maximum(0,length-np.maximum(0,32-before)))
    band=np.searchsorted(ENDS,origin)
    unsafe=y==1
    code=(band*5+task)*2+replay
    vals=[None,y==0,unsafe&(length<=8),unsafe&(length>8),y==2,length,late>0,
          late,unsafe&(after<=32),unsafe&(after>32),after>=origin,
          unsafe&(length<=4),unsafe&(length>4)&(length<=8)]
    out={}
    for name,ix in [('all',slice(None)),('first',first)]:
        def tally(v):
            c=np.bincount(code[ix],weights=None if v is None else v[ix],minlength=40)
            assert np.array_equal(c,c.astype(np.int64))
            return c.reshape(4,5,2).astype(np.int64)
        x=out[name]=np.stack([tally(v) for v in vals],-1)
        np.testing.assert_array_equal(x[...,0],x[...,1:5].sum(-1))
        np.testing.assert_array_equal(x[...,2:4].sum(-1),x[...,8:10].sum(-1))
        np.testing.assert_array_equal(x[...,2],x[...,11:13].sum(-1))
        np.testing.assert_array_equal(x[2:,:,1,5],x[2:,:,1,7])
        assert not x[2:,:,1,8].any() and (x[...,7]<=x[...,5]).all()
    return out


def summarize(root,arm,n):
    assert arm in RULES and n in (36,4000)
    seed0,age=RULES[arm]
    name=arm.capitalize()+f'GrowplainS{seed0}U{n}'
    p=Path(name+'.json')
    audit=json.loads(p.read_bytes())
    ref=Path('choice97'+arm+str(n)+'.json')
    q=json.loads(ref.read_bytes())
    assert q['sha']==digest(p) and q['arm']==arm and q['updates']==n
    assert audit['stem']==name and audit['age']==age+n and audit['bank']==BANK
    rows=[]
    for j,(a,r) in enumerate(zip(audit['ranks'],q['ranks'],strict=True)):
        seed=r['seed']
        assert seed==seed0+j==a['seed']
        folder=root/name
        control=checked(folder/f'control-{seed}.pt',a['record'])
        proof=checked(folder/f'pool-{seed}.pt',a['tape'])['recovery']
        failures=checked(folder/f'coverage-control-{seed}.pt',a['coverage'])['rows'].numpy()
        reset=control['draw_summary']['resets'].numpy()
        tasks=control['slots']['cells'].numpy()%5
        z=eligible(reset,failures,proof['rows'].numpy(),WIDTH,n*32,tasks,seed)
        finish,length,starts,work=windows(reset,z,WIDTH,n*32)
        assert starts==r['starts'] and work==r['steps']
        uid=z['id']
        first=np.zeros(len(uid),dtype=bool)
        first[np.unique(uid,return_index=True)[1]]=True
        d=count(8+z['prior'][uid],z['coins'],z['task'][uid],length,z['y'],first)
        for key,x in d.items():
            np.testing.assert_array_equal(x[...,:6].sum(0),np.asarray(r['raw'][key]).sum(1)[...,:6])
        rows.append(dict(seed=seed,starts=starts,steps=work,**{k:x.tolist() for k,x in d.items()}))
    assert len(rows)==2
    return dict(arm=arm,n=n,parent=ref.name,sha=digest(ref),bands=ENDS,fields=FIELDS,ranks=rows)


if __name__=='__main__':
    torch.set_num_threads(2)
    folder,arm,n=sys.argv[1:]
    print(json.dumps(summarize(Path(folder)/'target20/search',arm,int(n)),allow_nan=False,separators=(',',':')))
