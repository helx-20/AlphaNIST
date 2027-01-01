"""Sampling and normalization within actual 112k-114k trajectories. Read receipts only."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from wpick_affine import digest, measure, summary

PARENT='3cacce8ec307045c3f9562a98d67240dbee66bc54d3773d88d2ed829c6c7dc7d'
B='fd80eb52ae243386d6df9134dcb1dfdac0bf43ba'
M='a37f84f43e9a2c0dde79572310b156240b83478e'
C='0bb6d371b7980c54bc28f43aa89acde55b5a1616'
ARMS={'bendr':(B,'uniform'),'bendw':(B,'focus'),'caplow':(C,'limited'),'caphigh':(C,'moderate'),
      'midr':(M,'uniform'),'midw':(M,'focus'),'midm':(M,'centered'),'midh':(M,'half')}


def split(z,n=4096):
    """Back out the column index from chronological (block, tick, lane), including multiple endings."""
    raw=z['lost']
    assert raw.ndim==1 and raw.dtype==torch.int32
    packed=raw.numpy().astype(np.int64)
    u=packed//2
    assert ((0<=u)&(u<128*n)).all() and (np.diff(u)>0).all()
    # A terminal unsafe on the time limit is classified as unsafe.
    col=u//(32*n)*n+u%n
    kind=packed%2
    picked=np.zeros(4*n,dtype=bool)
    picked[z['ids'].numpy()]=True
    assert picked.sum()==n
    counts=np.bincount(2*col+kind,minlength=8*n).reshape(4*n,2)
    groups=z['groups'].numpy()
    assert groups.shape==(2,2,5)
    assert groups.sum((1,2)).tolist()==[32*n,96*n]
    assert groups[:,1,:].sum(1).tolist()==[int(counts[m].sum()) for m in (picked,~picked)]
    return counts,picked


def row(z,method,n=4096):
    stats=measure(z,n)
    w,s,t,_=z['aux'].numpy().T
    p=z['pi'].numpy()
    m=s.mean()/32
    e=t-2*m*s+32*m*m
    assert (e>0).all()
    obj=(w/32)**2*e
    stats['proxy']=float(np.sum(obj/(4*p))/obj.sum())
    stats['expected_offset']=float((p-.25)@s/(32*n*z['sd']))
    stats['shift_abs']=abs(stats['shift'])
    # Check the normalization in population units, not relative to a random rounded sum.
    r=z['sd']-1.e-8
    sel=z['ids'].numpy()
    avg=s[sel].sum()/(32*n)
    predicted=(e[sel].sum()-n*32*(avg-m)**2)/(n*32-1)
    assert predicted>0
    np.testing.assert_allclose(np.sqrt(predicted)+1.e-8,(r+1.e-8)*stats['selected_sd_ratio'],rtol=2e-6,atol=2e-7)
    if method=='uniform':
        assert (p==.25).all() and abs(stats['proxy']-1.)<1e-12
    if method=='centered':
        assert abs(stats['expected_offset'])<1e-8
    if method in ('limited','moderate'):
        assert stats['expected_share']<=dict(limited=.375,moderate=.50)[method]+1e-8
    counts,picked=split(z,n)
    # Integer classes: 0 no failure terminal in the block, 1 timeout only, 2 unsafe only, 3 both.
    cls=(counts>0)@np.array([1,2])
    assert cls.shape==(4*n,)
    detail=np.stack([np.bincount(cls,weights=q,minlength=4) for q in
                     (np.ones(len(p)),picked.astype(float),e/e.sum(),e*p/e.sum(),e*picked/e.sum(),obj/obj.sum())])
    # Count all terminal events, not unique columns.
    exits=np.stack([counts.sum(0),picked@counts,p@counts,(picked/(4*p))@counts])
    np.testing.assert_allclose(detail.sum(1),[4*n,n,1.,stats['expected_share'],stats['centered_share'],1.])
    assert exits[0].sum()==stats['failure_all'] and exits[1].sum()==stats['failure_used']
    assert np.isfinite(detail).all() and np.isfinite(exits).all()
    return stats,detail,exits


def block(rows):
    s,t,e=zip(*rows)
    d=summary(s)
    totals=np.sum(e,axis=0)
    a=np.mean(t,axis=0)
    assert totals[0].sum()==d['failure_all'] and totals[1].sum()==d['failure_used']
    return dict(pools=len(rows),columns=a.tolist(),events=totals.tolist(),metrics=d)


def run(root,tag,updates):
    rev,method=ARMS[tag]
    assert updates in (36,4000 if rev==B else 2000)
    keep=min(2000,updates)
    name=tag.capitalize()+'GrowplainS94U'+str(updates)
    f=Path(name+'.json')
    d=json.loads(f.read_bytes())
    assert (d['code'],d['stem'],d['method'],d['parent'])==(rev,name,tag,PARENT)
    assert d['age']==112000+updates and d['solver_faults']==d['entropy_off']==0 and d['entropy_on']==updates
    assert d['total']['steps']==1048576*updates and d['total']['selected']==262144*updates
    assert [r['seed'] for r in d['ranks']]==[94,95]
    found=[]
    proofs=[]
    for rank,meta in enumerate(d['ranks']):
        path=root/'target20'/'search'/name/f'groups-{rank}.pt'
        h=meta['hashes'][path.name]
        assert digest(path)==h
        proofs.append(h)
        book=torch.load(path,weights_only=True,map_location='cpu',mmap=True)
        assert book['rank']==rank and book['method']==method and len(book['rows'])==book['updates']==updates
        assert book['ticks']==128*updates and [v['step'] for v in book['rows']]==list(range(1,updates+1))
        summary_rows=[row(z,method) for z in book['rows']]
        del book
        values=np.sum([a[-1] for a in summary_rows],axis=0)
        # Cross-check against a different reconstruction using the full physical clocks.
        crossed=np.asarray(meta['crossed'])
        assert crossed.shape==(2,2,3)
        timeout,safety=np.stack([values[1],values[0]-values[1]]).T
        assert np.array_equal(crossed[:,:,2].sum(1),safety)
        assert np.array_equal(crossed[:,:,1].sum(1),safety+timeout)
        found.append(summary_rows[:keep])
    width=min(500,keep)
    windows=[block(found[0][i:i+width]+found[1][i:i+width]) for i in range(0,keep,width)]
    whole=block(found[0]+found[1])
    np.testing.assert_allclose(np.sum([w['events'] for w in windows],axis=0),whole['events'])
    if updates==keep:
        assert whole['metrics']['failure_all']==d['total']['failed']
        assert whole['metrics']['failure_used']==d['total']['selected_failures']
    return dict(arm=tag,receipt=digest(f),name=name,groups=proofs,source=digest(Path(__file__)),updates=updates,keep=keep,
                method=method,start=PARENT,whole=whole,windows=windows)


if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])),allow_nan=False,indent=2))
