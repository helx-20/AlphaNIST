"""Reported natural retry pairs: separate the original eight steps from later hazards."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from return_predict import classify,events,panel,ORDER,AGE
from return_reuse import eligible
from dense_exposure import ARMS,PARENT,BANK,WIDTH,checked,earlier,digest

PIN={36:'fa01688b70677c3f354fa9eb7e1c7e7caa5218fd902936318bed4992c1f3d9dd',
     4000:'9047b22628665206ed9a1bbf0ee2505a9dc32433f46cfc35dbeac7353f5e0549'}
LABELS=('success','unsafe12','unsafe34','unsafe56','unsafe78','unsafe_later','timeout')
SIMPLE=np.array([0,1,1,1,1,1,2],int)


def detail(y,length,clock):
    assert y.shape==length.shape==clock.shape and np.isin(y,[0,1,2]).all()
    assert (length>0).all() and (clock>0).all() and (clock<=342).all()
    assert (length+clock<=350).all() and ((length+clock)[y==2]==350).all()
    out=np.where(y==1,np.minimum(5,(length+1)//2),np.where(y==2,6,0))
    assert np.array_equal(SIMPLE[out],y)
    return out


def refine(d,finish,prior):
    """Ready is the later end clock of the earliest two launches. Ties excluded."""
    hit=d['id'][d['coins']]
    start=d['draw'][d['coins']]
    age=d['prior'][hit]
    labels=detail(d['y'][d['coins']],finish-start,age)
    due=np.full(len(d['write']),np.iinfo(np.int64).max)
    due[prior['ids']]=prior['initial']
    next_idx=np.flatnonzero(start>due[hit])
    pos=next_idx[np.argsort(hit[next_idx],kind='stable')]
    state,i,num=np.unique(hit[pos],return_index=True,return_counts=True)
    ok=num>=2
    ix=np.searchsorted(prior['ids'],state[ok])
    assert np.array_equal(ix,np.flatnonzero(prior['more']>=2))
    late=np.stack([pos[i[ok]],pos[i[ok]+1]],1)
    assert (start[late]>prior['initial'][ix,None]).all()
    assert np.array_equal(hit[late],np.repeat(prior['ids'][ix,None],2,axis=1))
    vals=labels[late]
    assert np.array_equal(SIMPLE[vals],prior['walk'][ix])
    return ix,vals,labels


def summarize(d,finish,r,old):
    ix,out,labels=refine(d,finish,r)
    w=len(LABELS)
    def tab(x):
        a=np.bincount(w*x[:,0]+x[:,1],minlength=w*w).reshape(w,w)
        assert a.sum()==len(x)
        return a
    def fold(mask,prev):
        a=tab(out[mask])
        simple=np.eye(3,dtype=int)[SIMPLE]
        assert np.array_equal(simple.T@a@simple,prev['pairs'])
        assert a.sum()==prev['eligible'] and a[0,1:].sum()+a[1:,0].sum()==prev['changed']
        return a.tolist()
    results=[]
    for i,g in enumerate(old):
        mask=r['cls'][ix]==i
        total=fold(mask,g['summary'])
        cells=[[fold(mask&(r['task'][ix]==k)&(r['age'][ix]==j),g['cells'][k][j])
                for j in range(4)] for k in range(5)]
        assert np.array_equal(np.sum(cells,(0,1)),total)
        results.append(dict(pairs=total,cells=cells,offer=g['summary']['offered']))
    return dict(pairs=results,retry_rows=np.bincount(labels,minlength=w).tolist())


def read(root,arm,n,tasks,base):
    name=ARMS[arm]+'GrowplainS80U'+str(n)
    p=Path(name+'.json')
    assert digest(p)==base['sha']
    audit=json.loads(p.read_bytes())
    assert audit['stem']==name and audit['age']==84000+n and audit['parent']==PARENT
    assert audit['entropy_on']==n and audit['solver_faults']==0 and audit['bank']==BANK
    result=[]
    for rank,seed,earlier_rank in zip(audit['ranks'],(80,81),base['ranks'],strict=True):
        place=root/name
        assert rank['seed']==earlier_rank['seed']==seed
        for x,y in [('record','reset'),('tape','recovery'),('coverage','coverage')]:
            assert rank[x]==earlier_rank[y]
        control=checked(place/f'control-{seed}.pt',rank['record'])
        proof=checked(place/f'pool-{seed}.pt',rank['tape'])['recovery']
        failures=checked(place/f'coverage-control-{seed}.pt',rank['coverage'])['rows'].numpy()
        reset=control['draw_summary']['resets'].numpy()
        assert np.array_equal(control['slots']['cells'].numpy()%5,tasks)
        assert len(reset)==rank['completed']+WIDTH and len(failures)==rank['raw_failures']
        d=eligible(reset,failures,proof['rows'].numpy(),WIDTH,n*32,tasks,seed)
        ready=events(d,reset,failures,proof['rows'].numpy(),WIDTH,n*32)
        r=classify(d,ready)
        assert panel(r)==earlier_rank['groups']
        total=summarize(d,ready,r,earlier_rank['groups'])
        assert sum(total['retry_rows'])==int(d['coins'].sum())
        result.append(dict(seed=seed,**total))
    return dict(sha=digest(p),ranks=result)


def build(folder,n):
    root=Path(folder)/'target20/search'
    cells,_=earlier(root)
    old=Path(f'predict97back{n}.json')
    assert digest(old)==PIN[n]
    base=json.loads(old.read_bytes())
    assert base['classes']==ORDER and base['steps']==n*32 and base['ages']==AGE
    return dict(before=old.name,sha=PIN[n],steps=n*32,last_eligible=n*32-350,
                labels=LABELS,classes=ORDER,ages=AGE,lead=8,
                arms={a:read(root,a,n,cells%5,base['arms'][a]) for a in ARMS if a.startswith('back')})


if __name__=='__main__':
    torch.set_num_threads(2)
    folder,n,out=sys.argv[1:]
    study=build(Path(folder),int(n))
    with open(out,'x') as f:
        json.dump(study,f,sort_keys=True,allow_nan=False)
        f.write('\n')
    for a,v in study['arms'].items():
        p=np.sum([[c['pairs'] for c in r['pairs']] for r in v['ranks']],0)
        print(a,(p[:,0,1:]+p[:,1:,0]).tolist())
