"""Track the same five starting slots in all 66/67 zero-bonus screening runs."""
import numpy as np

from admitted_mass import coefficient_stats
from risk_coverage import FIELDS
from state_risk import digest,load
from tree_slots import SLOT_FIELDS


# Selected solely on the matched ordinary training trace. These are local IDs.
FIXED={66:[358,4743,4840],67:[152,1981]}


def summary(counts,rows,mask):
    """Count actions even if unfinished. Aggregate terminal weights before squaring."""
    assert rows.ndim==counts.ndim==2 and rows.shape[1]==len(FIELDS)
    assert mask.shape==(len(counts),) and mask.dtype==bool
    assert np.isfinite(rows).all() and (rows[:,4:6]>0).all()
    roots,slots=rows[:,1:3].T.astype(np.int64)
    assert (rows[:,1:3]%1==0).all() and ((slots>=0)&(slots<len(mask))).all()
    order=roots.argsort()
    assert ((np.diff(roots[order])!=0)|(np.diff(slots[order])==0)).all()
    use=mask[slots]
    n,done,failed,safe,*_=map(int,counts[mask].sum(0))
    assert use.sum()==failed and rows[use,3].sum()==safe and n>=done>=failed>=safe>=0
    data=dict(steps=n,done=done,failed=failed,safety=safe,clean=done-failed)
    for k,w in [('collection',rows[:,4]),('loss',rows[:,5].astype(np.float32).astype(float))]:
        data[k]=coefficient_stats(roots[use],slots[use],w[use],None)
    return data


def split(counts,rows,mask):
    full=summary(counts,rows,np.ones_like(mask))
    fixed=summary(counts,rows,mask)
    other=summary(counts,rows,~mask)
    for field in ('collection','loss'):
        for k,v in full[field].items():
            if k.endswith('_ess'):
                continue
            np.testing.assert_allclose(v,fixed[field][k]+other[field][k],rtol=1.e-10,atol=1.e-7)
    return dict(all=full,fixed=fixed,other=other)


def run(target,training):
    assert list(training)[0]=='ordinary'
    catalogs=[r['bank'] for r in training['ordinary']['ranks']]
    assert len(catalogs)==len(set(catalogs))==2
    out={}
    for name,ref in training.items():
        assert name==ref['name'] and ref['updates']==1000 and ref['entropy']==0.
        folder=target/'search'/ref['stem']
        counters,events,masks=[],[],[]
        individual=[]
        for j,(seed,ids) in enumerate(FIXED.items()):
            meta=ref['ranks'][j]
            f=f"{ref['arm']}-{seed}.pt"
            source=folder/f
            billing=folder/('coverage-'+f)
            assert meta['record']==digest(source) and meta['coverage']==digest(billing)
            a,b=load(source),load(billing)
            assert a['seed']==meta['seed']==seed and a['bank']==catalogs[j]==meta['bank']
            assert a['ticks']==b['ticks']==32000 and b['n']==4096 and b['loss']
            assert b['fields']==list(FIELDS) and a['slots']['fields']==list(SLOT_FIELDS)
            v=a['slots']['counts'].numpy().sum(0)
            assert v.shape==(8192,len(SLOT_FIELDS)) and v[:,0].sum()==32000*4096
            selected=np.isin(np.arange(len(v)),ids)
            if name=='ordinary':
                assert np.array_equal(selected,(v[:,1]>0)&(v[:,1]==v[:,2]))
            x=b['rows'].numpy().copy()
            for col,take in [(2,x[:,3]>=0),(3,x[:,3]==1)]:
                np.testing.assert_array_equal(np.bincount(x[take,2].astype(int),minlength=len(v)),v[:,col])
            for i in ids:
                individual.append(dict(seed=seed,slot=i,cell=int(a['slots']['cells'][i]),
                                       **summary(v,x,np.arange(len(v))==i)))
            # Disambiguate equal root and slot numbers on the two workers.
            x[:,1]+=j*32001*4096
            x[:,2]+=j*len(v)
            counters.append(v)
            events.append(x)
            masks.append(selected)
        p=split(np.concatenate(counters),np.concatenate(events),np.concatenate(masks))
        for k in ('steps','done','failed','safety'):
            assert p['all'][k]==ref['total'][k]
        for k,v in ref['coefficients']['any'].items():
            np.testing.assert_allclose(p['all']['loss'][k],v,rtol=1.e-10,atol=1.e-7)
        if 'concentration' in ref:
            for k,v in ref['concentration']['any']['reset'].items():
                np.testing.assert_allclose(p['all']['collection'][k],v,rtol=1.e-10,atol=1.e-7)
        p['slots']=individual
        if name!='ordinary':
            a=out['ordinary']
            change=p['all']['failed']-a['all']['failed']
            part=p['fixed']['failed']-a['fixed']['failed']
            assert change-part==p['other']['failed']-a['other']['failed']
            p['extra']=dict(total=change,fixed=part,other=change-part,
                            fraction=part/change if change>0 else None)
        out[name]=p
    return out
