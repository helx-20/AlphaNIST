"""Bind each prediction, probability and held-out statistic to the registered sources."""
from pathlib import Path
import json,sys
import numpy as np
from repeat_law import fingerprint,law,batch
from repeat_fit import check,source,summarize,PARAMS,FILES
from repeat_stats import CODES,PAIRS,COLS,batch_sums,moments,compare

FIT='ad7e61e4c7de39846faaffdf3d9a283e7b3926a91946e2aa208cce9b4d70e4ce'


def check_laws(folder,p,q):
    file=folder/'repeatFit112.json'
    assert check(file)==FIT
    doc=json.loads(file.read_bytes())
    assert doc['target']==fingerprint(p) and doc['params']==PARAMS and doc['files']==FILES
    with np.load(folder/'repeatTables112.npz',allow_pickle=False) as a:
        assert set(a.files)==set(doc['tables'])==set(CODES)|{'pureR'}
        tables={k:law(a[k]) for k in a.files}
    for k,u in tables.items():
        assert u.shape==p.shape and summarize(u,p,q)==doc['tables'][k]
    np.testing.assert_array_equal(tables['current'],q)
    np.testing.assert_array_equal(tables['uniform'],np.full(len(q),1/len(q)))
    np.testing.assert_array_equal(tables['slot'],np.load(folder/'slotQ80.npy',allow_pickle=False))
    prev=q
    for m in 'RXTG':
        t=doc['trees'][m]
        a=t['alpha']
        assert a==t['grid'][int(np.argmin(t['objective']))]
        np.testing.assert_array_equal(tables[m],(1.-a)*prev+a*tables['pure'+m])
        prev=tables[m]
    return tables


def breakdown(data,visits,tables):
    i,_,v,_=data
    q=tables['current']
    x=np.minimum(visits[i],3)
    out={'n':np.bincount(x,minlength=4).tolist()}
    for k in ('T','G','X','current','slot'):
        u=v[:,0]*q[i]/tables[k][i]
        out[k]=(np.bincount(x,weights=u,minlength=4)/len(i)).tolist()
    return out


def score(folder):
    p,q,raw=source(folder)
    tables=check_laws(folder,p,q)
    eq=[np.array_equal(tables[a],tables[b]) for a,b in PAIRS]
    seen=sum(np.bincount(batch(raw,k)[0],minlength=len(p)) for k in range(3))
    by={}
    blocks=[]
    for k,name in enumerate(('mirror','loan'),5):
        val=batch(raw,k)
        sums=batch_sums(val,tables)
        blocks.append(sums)
        base,metric=moments(sums.sum(0))
        out=breakdown(val,seen,tables)
        assert len(val[0])==int(sums[:,0].sum())==sum(out['n'])==(152202 if k==5 else 76237)
        for m in out:
            if m!='n':
                np.testing.assert_allclose(sum(out[m]),metric[0,CODES.index(m),0],rtol=1e-11)
        by[name]=dict(n=sum(out['n']),seen=out,means=base[0].tolist(),metrics=metric[0].tolist(),sums=sums.tolist())
    return dict(fit=FIT,order=CODES,metrics=COLS,panels=by,**compare(blocks,eq))


if __name__=='__main__':
    assert len(sys.argv)==3
    doc=score(Path(sys.argv[1]))
    with Path(sys.argv[2]).open('x') as f:
        json.dump(doc,f,separators=(',',':'),allow_nan=False)
        f.write('\n')
    print(check(Path(sys.argv[2])),doc['critical'],doc['passes'],doc['beats_frame'])
    for k,x in doc['contrasts'].items():
        print(k)
        for c,u in x.items():
            print(c,*[round(100*v['mean'],3) for v in u.values()],np.round(np.array(u['raw']['ci'])*100,3))
