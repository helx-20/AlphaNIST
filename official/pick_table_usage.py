"""Read the selected failure rows in their physical ledger after the complete rollout was audited."""
from pathlib import Path
import sys,json
import numpy as np
import torch
from state_risk import load
from pick_tables import TAGS,digest,WIDTH,TICKS


def run(root,k):
    assert k in (84,86,88,90)
    result={}
    files={}
    for code,method in TAGS.items():
        stem=method.capitalize()+f'GrowplainS{k-4}U2000'
        name=Path(stem+'.json')
        report=json.loads(name.read_bytes())
        files[name.name]=digest(name)
        rows=[]
        assert report['method']==method and report['age']==(k+2)*1000
        assert report['total']['steps']==TICKS*WIDTH*2
        for j,r in enumerate(report['ranks']):
            seed=k-4+j
            f=root/'target20'/'search'/stem/f'coverage-control-{seed}.pt'
            assert r['seed']==seed and digest(f)==r['hashes'][f.name]
            d=load(f)
            assert d['loss'] and d['n']==WIDTH and d['ticks']==TICKS
            assert d['fields']==['index','root','slot','safety','weight','normalized_weight','draw_multiplicity']
            data=d['rows'].double().numpy()
            index,orig,slot,safe,w,a,mul=data.T
            assert np.isfinite(data).all() and (w>0).all() and (a>0).all() and np.isin(safe,[0,1]).all()
            assert len(data)==len(np.unique(index))==len(np.unique(orig))==r['selected_failures']
            assert index.min()>=0 and index.max()<WIDTH*TICKS
            assert (abs(a-mul)<1+1.e-8).all() and (mul>=0).all() and (mul%1==0).all()
            if code=='W':
                np.testing.assert_allclose([w.sum(),a.sum()],[r['selected_failure_weight'],r['selected_failure_normalized']],rtol=1e-12)
            rows.append([np.count_nonzero(safe),len(data),w.sum(),a.sum(),np.square(w).sum(),np.square(a).sum(),mul.sum()])
        z=np.sum(rows,axis=0)
        assert j==1 and z[1]==report['total']['selected_failures']
        result[code]=dict(picked=int(z[1]),safe=int(z[0]),weight=z[2],normalized=z[3],draws=int(z[6]),
                          weighted_ess=z[2]**2/z[4],normalized_ess=z[3]**2/z[5])
    return dict(start=k,rows=result,files=files,program=digest(Path(__file__)),calculator=digest(Path(__file__).with_name('pick_tables.py')))


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=2,allow_nan=False))
