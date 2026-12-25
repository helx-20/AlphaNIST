"""Reconstruct each reported coefficient using only the audited release summaries."""
import hashlib,json
from pathlib import Path
import numpy as np
from stop_stats import CAPS,AXES,REFS,FIT,TEST,inference,price_edge,factors
from stop_report import check,CODE,SLOT

ROOT=Path(__file__).resolve().parent


def close(x,y):
    np.testing.assert_allclose(x,y,rtol=1.e-10,atol=1.e-12)


def verify_fit(d):
    assert len(d['flow'])==3 and len(d['model']['rules'])==3
    x=np.asarray(d['flow'])
    assert x.shape==(3,6) and (x>=0).all() and (x==np.floor(x)).all()
    assert x[0,0]==d['test'] and (x[1:,0]==x[:-1,3]).all()
    assert (x[:,0]==x[:,1:4].sum(1)).all() and (x[:,2]==x[:,4:].sum(1)).all()
    prev=d['train']
    for r in ('1','2','3'):
        block=d['model']['rules'][r]
        n=0
        for b in ('1','2'):
            m=block[b]
            assert type(m['n']) is int and m['n']>=0
            n+=m['n']
            if m['n']>=64:
                assert len(m['mean'])==len(m['sd'])==6 and len(m['beta'])==28
                assert (np.array(m['sd'])>=0).all() and np.isfinite(m['mean']+m['sd']+m['beta']).all()
            else:
                assert list(m)==['n']
        assert n<=prev
        prev=n


def results(x,base):
    assert x['mode']=='formal' and x['fit']==[20100,20195] and x['test']==[20196,20387]
    a=np.asarray(base['measure'])
    z=np.asarray(x['totals'])
    assert z.shape==(TEST,23) and a.shape==(FIT+TEST,17)
    np.testing.assert_array_equal(z[:,:5],a[FIT:,:5])
    y=z[:,5:].reshape(-1,2,3,3)
    ss=x['stats']
    ref=inference(z,np.asarray(ss['identical']))
    assert ss.keys()==ref.keys()
    for k in ref:
        if k in ('critical','costs','unsplit'):
            close(ss[k],ref[k])
        elif k=='rows':
            assert list(ss[k])==list(CAPS)
            for c in CAPS:
                assert list(ss[k][c])==list(REFS)
                for j in REFS:
                    assert list(ss[k][c][j])==list(AXES)
                    for axis in AXES:
                        v=ss[k][c][j][axis]
                        u=ref[k][c][j][axis]
                        assert v.keys()==u.keys() and v['same']==u['same']
                        close([v['value'],v['se'],*v['joint']],[u['value'],u['se'],*u['joint']])
        else:
            assert ss[k]==ref[k]
    for j,cap in enumerate(CAPS):
        d=x['detail'][cap]
        verify_fit(d)
        assert d['train']+d['test']==x['tally'][cap]['n']==base['release'][cap]['full']['n']
        v=a[:,11+3*j:14+3*j]
        edges=np.asarray(base['edge_rows']).reshape(-1,2,3,3)[:,j]
        m,l,values=price_edge(a[:FIT].sum(0),v[:FIT].sum(0),edges[:FIT].sum(0))
        assert m==d['model']['price'] and l+1==d['fixed']
        close(values,d['train_cost'])
        np.testing.assert_array_equal(v[FIT:],y[:,j,1])
        np.testing.assert_array_equal(edges[FIT:,l],y[:,j,2])
        p,q,n=factors(a[FIT:].sum(0),v[FIT:].sum(0))
        s=y[:,j,1,0]-y[:,j,0,0]
        assert (s>=0.).all() and (y[:,j,0,0]>=edges[FIT:,0,0]).all()
        cases=[v[FIT:].sum(0),*edges[FIT:].sum(0)[::-1],y[:,j,0].sum(0)]
        r=a[FIT:,1:4].sum(0)/a[FIT:,0].sum()
        for i,key in enumerate(AXES):
            u=d['hindsight'][key]
            assert len(u['counts'])==4 and min(u['counts'])>=0 and sum(u['counts'])==d['test']
            seen=[(r[0]+k[0]/n)*(r[i+1]-k[i+1]/n) for k in cases]
            close(seen,u['all_costs'])
            f=p-u['saved']/n
            g=q[i]+u['returned']/n
            assert f>0. and g>0. and 0.<u['cost']<=min(seen)*(1.+1.e-10)
            close([u['price'],u['cost']],[g/f,g*f])
            if ss['valid']:
                close([seen[-1],seen[0],seen[3-l]],np.asarray(ss['costs'])[j,:,i])
                close(ss['unsplit'][i],r[0]*r[i+1])
    return x


def load(root=ROOT):
    prior=None
    for mode in ('pilot','formal'):
        raw=(root/f'cut80{mode}.json').read_bytes()
        base=json.loads(raw)
        check(base,mode,prior)
        x=json.loads((root/f'stop80{mode}.json').read_bytes())
        assert x['table']==SLOT and x['code']==CODE and x['mode']==mode
        assert x['trial']==prior and x['source']==hashlib.sha256(raw).hexdigest()
        for cap in CAPS:
            assert x['tally'][cap]['n']==base['release'][cap]['full']['n']
        prior=x['source']
    return results(x,base)
