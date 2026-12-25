"""Audit current probabilities and recover only reference births from the 80k experiment."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from drift_read import sources,batch,read_unit,CODE
from drift_order import IDENTITY,FORMAL,PARENT,PRECISION
from stream_read import check,BANK,parent_risk,REFERENCE,score_table,check_law,sha,FIRST,STOP,END
from stream_evidence import reference
from fixed_laws import read,FIXED,stamp
from fixed_shift import summarize,analyze,NAMES

PINS={"slot":"fa1b84112c2d6d102c8fb294db1d1d0117944984d95dee90cc4dcd76c3f653cb","ten":"93312d7eaf0c5ea45dd58e20494674c977b4bade90fc87a69193d86f83a60941"}


def tables(root,work):
    material,seen,law,_,_=sources(root,work)
    cells=check(root,BANK)['cells']
    p,q=score_table(cells,parent_risk(root,'growplain',REFERENCE)['scores'])
    check_law('growplain',p,q,(p/q).float())
    np.testing.assert_array_equal(law[1],(p/q).float().numpy())
    np.testing.assert_array_equal(law[2],cells.numpy()%5)
    cdf=q.cumsum(0).numpy()
    cdf[-1]=1.
    np.testing.assert_array_equal(law[0],cdf)
    assert len(q)==262144 and (FIRST,STOP,END)==(352,416,768)
    for k,sig in PINS.items():
        assert sha(work/f'fixed72-{k}.npy')==sig
    x=np.column_stack([q.numpy(),np.full(len(q),1./len(q)),read(work,'ten'),read(work,'slot')])
    return material,seen,law,x


def run(jobs,root,work,source):
    material,seen,law,x=tables(root,work)
    f=work/'drift76formal.json'
    assert sha(f)==source
    d=json.loads(f.read_bytes())
    assert d['mode']=='formal' and d['version']==CODE and d['precision']==PRECISION
    assert tuple(d[k] for k in ('policy','nets','table','risk'))==IDENTITY
    assert d['parent']==PARENT and d['window']==[FIRST,STOP] and d['horizon']==END
    assert d['count']==len(d['measure'])==288 and len(d['records'])==576
    assert list(FORMAL)==[('First',19100),('Second',19196),('Third',19292)]
    data={k:[] for k in ('slot','steps','values','block')}
    starts=set()
    for label,first in FORMAL:
        folder,cards=batch(jobs,'Judge',label,96)
        for i in range(first,first+96):
            b=i-19100
            totals=[]
            for rank in (0,1):
                r,y,j,rec=read_unit(folder,i,rank,'judge',law,material,seen,cards)
                m=d['records'][b*2+rank]
                assert all(m[k]==v for k,v in rec.items())
                assert m['reference']==r['refs'] and r['center']==d['center']['sha']
                assert r['initial'] not in starts
                starts.add(r['initial'])
                z=y['reference']
                totals.append(reference(r,z,j))
                for k in data:
                    val=np.full(r['refs'],b,np.int64) if k=='block' else z[k].numpy().copy()
                    assert len(val)==r['refs']
                    data[k].append(val)
            np.testing.assert_allclose(np.sum(totals,axis=0),d['measure'][b][:4],rtol=2.e-12,atol=1.e-10)
        print('verified',label,file=sys.stderr,flush=True)
    assert len(starts)==576 and sha(f)==source
    z={k:np.concatenate(v) for k,v in data.items()}
    assert len(z['slot'])==d['detail']['reference']
    t,diag=summarize(x,n=288,**z)
    np.testing.assert_allclose(t[:,:4],np.array(d['measure'])[:,:4],rtol=1.e-11,atol=1.e-10)
    stats=analyze(t)
    np.testing.assert_allclose(stats['means'][0],d['detail']['mean'][:3],rtol=1.e-11)
    hashes={k:stamp(x[:,j]) for j,k in enumerate(NAMES)}
    assert all(hashes[k]==v for k,v in FIXED.items())
    return dict(source=source,identity=IDENTITY,code=CODE,center=d['center']['sha'],parent=PARENT,
                hashes=hashes,files=PINS,window=d['window'],records=len(starts),n=len(z['slot']),
                distinct=len(np.unique(z['slot'])),counts=t.tolist(),diagnostics=diag,stats=stats)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(*map(Path,sys.argv[1:-1]),sys.argv[-1]),indent=1,allow_nan=False))
