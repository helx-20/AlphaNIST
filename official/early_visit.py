"""First visits and repeated early safety failures on training data alone."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from dense_exposure import digest, checked, SLOTS, WIDTH, FIELDS, BANK, failed_rows

RECEIPTS={
    76:"7b4f78fc9abfe8d5207e62f62c7375c30c59de62d29e7611f182f3f0a1be5ec0",
    78:"6fbbf7adf59e92abb88c444a87554f624ce1cf83a0f8133ef7174c275aa09b0d",
    80:"b1646cf7bb4a9818c729067b4ccab0eed4a87a998f870ec09de8dac4b234a095",
    82:"25c8d626cd0e35efffe3c2b8bba6a38a0d48012e393ec5bea1bad49a6e1d3bdc"}
INF=np.iinfo(np.int64).max
FIELDS_V=['complete','safety1_8','safety9_32','safety33_350','timeout']
TICKS=128000

def visit(resets,d,counts,rank,ticks=TICKS,width=WIDTH):
    """Sort by (tick, rank, lane) among completed starts, excluding the last open draw per lane."""
    n=len(counts)
    assert counts.shape==(n,4) and 0<=rank<=1
    root,slot=resets.T
    assert root.dtype.kind=='i' and np.array_equal(root[:width],np.arange(width))
    assert (np.diff(root)>0).all() and root[-1]<(ticks+1)*width and ((slot>=0)&(slot<n)).all()
    assert (d['prior']==0).all()
    lane=root%width
    last=np.full(width,-1,np.int64)
    np.maximum.at(last,lane,np.arange(len(root)))
    assert last.min()>=0
    keep=np.ones(len(root),bool)
    keep[last]=False
    assert (~keep).sum()==width
    result=np.zeros(len(root),np.int8)
    fr=d['end']-(d['length']-1)*width
    loc=np.searchsorted(root,fr)
    assert np.array_equal(root[loc],fr) and np.array_equal(slot[loc],d['slot'])
    assert keep[loc].all() and (d['end']<ticks*width).all() and len(np.unique(loc))==len(loc)
    result[loc]=np.where(d['safety']==0,4,1+(d['length']>8).astype(int)+(d['length']>32))
    total=np.zeros((n,5),np.int64)
    total[:,0]=np.bincount(slot[keep],minlength=n)
    for j in range(1,5):
        total[:,j]=np.bincount(slot[result==j],minlength=n)
    assert np.array_equal(total[:,0],counts[:,1])
    assert np.array_equal(total[:,1:].sum(1),counts[:,2])
    assert np.array_equal(total[:,1:4].sum(1),counts[:,3])
    assert total[:,0].sum()==len(root)-width and total[:,1:].sum()==len(fr)
    ix=np.full(n,len(root),np.int64)
    np.minimum.at(ix,slot[keep],np.flatnonzero(keep))
    key=np.full(n,INF,np.int64)
    first=np.full(n,-1,np.int8)
    seen=ix<len(root)
    z=ix[seen]
    key[seen]=(root[z]//width*2+rank)*width+lane[z]
    first[seen]=result[z]
    return total,key,first

def combine(a,b):
    score=a[0]+b[0]
    key=np.minimum(a[1],b[1])
    assert np.all((a[1]!=b[1])|(key==INF))
    first=np.where(a[1]<b[1],a[2],b[2])
    assert np.array_equal(score[:,0]==0,first==-1)
    assert ((score[:,0]-score[:,1:].sum(1))>=(first==0)).all()
    for j in range(1,5):
        assert (score[:,j]>=(first==j)).all()
    return score,key,first

def read(root,seed,prev=None):
    stem=f'SearchGrowplainS{seed}U4000'
    base=root/stem
    file=Path(stem+'.json')
    assert digest(file)==RECEIPTS[seed]
    a=json.loads(file.read_bytes())
    assert a['method']=='growplain' and a['arm']=='control' and a['stem']==stem
    assert a['bank']==BANK and a['solver_faults']==0 and a['entropy_on']==4000 and a['entropy_off']==0
    assert a['age']==(80+(seed-76)*2)*1000 and a['ticks']==TICKS
    assert [r['seed'] for r in a['ranks']]==[seed,seed+1]
    assert prev is None or a['parent']==prev
    outputs=[]
    cells=None
    for k,rank in enumerate(a['ranks']):
        s=seed+k
        c=checked(base/f'control-{s}.pt',rank['record'])
        v=checked(base/f'coverage-control-{s}.pt',rank['coverage'])
        tape=checked(base/f'pool-{s}.pt',rank['tape'])
        assert 'recovery' not in tape and tape['bank']==c['bank']==BANK and c['seed']==tape['seed']==s
        assert c['ticks']==v['ticks']==TICKS and v['n']==WIDTH and list(v['fields'])==FIELDS and v['loss']
        slots=c['slots']
        assert list(slots['fields'])[:4]==['steps','completed','failed','safety']
        assert not slots['counts'][[0,2]].any()
        assert cells is None or np.array_equal(cells,slots['cells'].numpy())
        cells=slots['cells'].numpy().copy()
        assert cells.shape==(SLOTS,) and ((0<=cells)&(cells<35)).all()
        counts=slots['counts'][1,:,:4].numpy()
        resets=c['draw_summary']['resets'].numpy()
        assert len(resets)==WIDTH+rank['completed'] and counts[:,0].sum()==WIDTH*TICKS
        d=failed_rows(v['rows'].numpy(),resets,np.zeros(len(resets),np.int8))
        assert len(d['slot'])==rank['raw_failures']==rank['unique_failed_starts']
        outputs.append(visit(resets,d,counts,k))
        del c,tape,v,slots,counts,resets,d
    return cells,a['model']['sha'],combine(*outputs)

CELL_SHA="8478842733e995515c9be5bc87ccd10c860cb7ff97ca7bfb146150082dc5be01"
COPY_SHA="7ae3ebb429a7f32d194d4cf3d35b00a710722f3e15a00d50461b550a40e5eaf3"

def summary(t,first,extra,mask):
    vis=mask&(first>=0)
    f=np.bincount(first[vis],minlength=5)
    f[0]=vis.sum()
    all_rows=t[mask].sum(0)
    assert (all_rows>=f).all()
    return dict(slots=int(mask.sum()),unseen=int((mask&~vis).sum()),
                extra=int(extra[mask].sum()),extra_slots=int((mask&(extra>0)).sum()),
                first=f.tolist(),all=all_rows.tolist())

def standard(task,hist,a,f):
    """Compare history with/without early safety, holding (task, n, total failures) fixed."""
    n=hist[:,0]
    count=hist[:,1:].sum(1)
    early=(hist[:,1:3].sum(1)>0)
    k=(count>0)&(count<n)&(f>=0)
    z,ids=np.unique(np.column_stack([task[k],n[k],count[k]]),axis=0,return_inverse=True)
    ids=ids.reshape(-1)
    adj=2*ids+early[k].astype(int)
    first=((f[k]==1)|(f[k]==2))
    rates=a[k,1:3].sum(1)/a[k,0]
    val=np.column_stack([np.ones(k.sum()),first,rates])
    totals=np.stack([np.bincount(adj,weights=w,minlength=2*len(z)) for w in val.T],-1).reshape(-1,2,3)
    out=[]
    for j in range(6):
        include=(totals[:,:,0]>0).all(axis=1)&((z[:,0]==j)|(j==5))
        u=totals[include]
        sample=u[:,:,0]
        if not len(u):
            out.append(None)
            continue
        den=sample.sum(axis=1)
        matched=np.average(u[:,:,1:]/sample[:,:,None],weights=den,axis=0)
        out.append(dict(strata=int(include.sum()),slots=sample.sum(0).astype(int).tolist(),
                        first=matched[:,0].tolist(),equal_slot=matched[:,1].tolist()))
    return out

def panel(task,hist,t,first,extra):
    n=hist[:,0]
    total=hist[:,1:].sum(1)
    early=hist[:,1:3].sum(1)
    mixed=(total>0)&(total<n)
    parts=[total==0,total==n,mixed&(early==0),mixed&(early==1),mixed&(early>=2)]
    assert np.all(np.sum(parts,axis=0)==1)
    groups=[*parts,mixed&(early>0),extra==0,extra>0,np.ones_like(mixed)]
    return dict(groups=[[summary(t,first,extra,g&((task==j)|(j==5))) for g in groups]
                        for j in range(6)],matched=standard(task,hist,t,first))

def main(folder,output):
    from dense_bag import signature,tally
    torch.set_num_threads(2)
    root=Path(folder)/'target20/search'
    model=None
    hist=np.zeros((SLOTS,5),np.int64)
    result=dict(fields=FIELDS_V,receipts=RECEIPTS,
                groups=['never','always','none_early','one_early','many_early','any_early_mixed',
                        'no_extra','has_extra','all'],bank=BANK,cells=CELL_SHA,copies=COPY_SHA,
                windows={},sources={})
    for seed in RECEIPTS:
        cells,model,(t,key,f)=read(root,seed,model)
        task=cells%5
        assert signature(cells)==CELL_SHA
        result['sources'][seed]=dict(model=model,total=t.sum(0).tolist())
        if seed<80:
            hist+=t
            continue
        n=hist[:,0]
        fail=hist[:,1:].sum(1)
        assert n.min()>=2 and n.sum()==35728420 and fail.sum()==979615
        m=tally(task,n,fail,1)
        assert signature(m)==COPY_SHA
        v=panel(task,hist,t,f,m-1)
        result['windows'][seed]=v
        print(seed,t.sum(0),v['matched'][-1],flush=True)
    with open(output,'x') as fd:
        json.dump(result,fd,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=2)
        fd.write('\n')

if __name__=='__main__':
    main(*sys.argv[1:])
