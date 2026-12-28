"""Read only training receipts and their four-way candidate partitions, no model writes."""
from pathlib import Path
from hashlib import sha256
import sys,json
import numpy as np
import torch
from packet_replay import verify_step
from packet_state import METHODS

ORDERS=('time','shuffle','balance')
def digest(p):
    h=sha256()
    with p.open('rb') as file:
        for chunk in iter(lambda:file.read(2**20),b''):
            h.update(chunk)
    return h.hexdigest()


def bins(scores,counts,picks,width):
    """Each pair has a common group draw, so average cards only after aligning group labels."""
    k=len(picks)
    assert k%width==0 and scores.shape==(k,2,3,2) and counts.shape==(k,2,4,2,5)
    assert np.isfinite(scores).all() and (scores>=0).all()
    assert (counts.sum((3,4))==32*4096).all() and (counts>=0).all()
    assert np.isin(picks,range(4)).all()
    merged=counts.sum(1)
    stats=merged.sum(3)
    assert (stats.sum(-1)==32*8192).all()
    failures=stats[:,:,1]
    n=np.arange(k)
    selected=merged[n,picks]
    result=[]
    for j in range(0,k,width):
        u=slice(j,j+width)
        z=scores[u].sum((0,1))
        assert (z[:2]>0).all()
        y=failures[u]
        used=selected[u]
        assert np.array_equal(y[n[u]-j,picks[u]],used[:,1,:].sum(1))
        s=y.mean(1)
        v=y.var(1,ddof=0)
        m=used[:,1].sum(1)-s
        result.append(dict(begin=j+1,end=j+width,sums=z.tolist(),ratios=(z[2]/z[:2]).tolist(),
                           balance_wins=(scores[u,:,2,:]<scores[u,:,:2,:].transpose(2,0,1,3)).sum((1,2)).tolist(),
                           group_mean=float(s.mean()),group_sd=float(v.mean()**.5),realized=float(m.sum()),
                           realized_sq=float(m@m),candidates=int(y.sum()),selected=used.sum(0).tolist(),
                           picks=np.bincount(picks[u],minlength=4).tolist()))
    return result


def collect(root,n):
    assert n in (36,2000)
    pair=Path(f'PacketPair86U{n}.json')
    data=json.loads(pair.read_bytes())
    assert data['updates']==n and data['solver_faults']==0 and data['sampled_steps']==n*4*8192*32
    result={}
    draw=None
    for tag,method in METHODS.items():
        stem=tag.capitalize()+f'GrowplainS80U{n}'
        path=Path(stem+'.json')
        assert digest(path)==data['receipts'][tag]
        row=json.loads(path.read_bytes())
        assert (row['updates'],row['method'],row['solver_faults'])==(n,tag,0)
        assert row['code']==data['code'] and row['parent']==data['parent']
        assert len(row['ranks'])==2 and row['stem']==stem
        scores=np.empty((n,2,3,2),float)
        counts=np.empty((n,2,4,2,5),np.int64)
        for r,meta in enumerate(row['ranks']):
            f=root/'target20'/'search'/stem/f'groups-{r}.pt'
            assert digest(f)==meta['hashes'][f.name]
            book=torch.load(f,map_location='cpu',weights_only=False)
            assert len(book['rows'])==book['updates']==n and book['rank']==r
            use=np.zeros(n,np.int64)
            for j,a in enumerate(book['rows']):
                verify_step(a,method,r,j+1)
                scores[j,r]=[a['scores'][m] for m in ORDERS]
                counts[j,r]=a['groups'].numpy()
                use[j]=a['which']
            if draw is None:
                draw=use.copy()
            np.testing.assert_array_equal(draw,use)
            np.testing.assert_array_equal(counts[:,r][np.arange(n),draw].sum(0),meta['selected_by_task'])
            assert np.bincount(use,minlength=4).tolist()==meta['pick_counts']
        for w in (n,100 if n>36 else 9):
            blocks=bins(scores,counts,draw,w)
            assert sum(b['candidates'] for b in blocks)==row['total']['failed']
            np.testing.assert_array_equal(np.sum([b['selected'] for b in blocks],0),row['total']['selected_by_task'])
            assert sum(b['end']-b['begin']+1 for b in blocks)==n
            result.setdefault(tag,{})[str(w)]=blocks
    return dict(n=n,projection_order=ORDERS,reference_pair=digest(pair),receipts=data['receipts'],results=result)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(collect(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))
