"""Validate the two parent pairs and separate failure efficiency from policy-gradient variance."""
from pathlib import Path
from hashlib import sha256
import json
import sys
import numpy as np
from failure_stats import (LAWS,ENERGIES,CLASSES,AXES,RULES,split,binary,values,data,inference)
from mirror_table_joint import CODE,ACTIVE,TRIAL,FIRST
from mirror_stats import metrics


def class_summary(stats,grams):
    n=stats[:,0].sum()
    assert (stats[:,0]>0.).all() and n==grams['roots']
    total=stats[:,9:13].sum(0)
    cross=np.asarray(grams['mean'])
    rows={}
    for k,lab in enumerate(CLASSES):
        x=stats[k]
        rows[lab]=dict(count=int(x[0]),share=x[0]/n,steps=x[1]/x[0],mass=x[2]/n,
                       target_steps=x[3]/x[2],weight_square=x[4]/x[0],weighted_steps=x[3],
                       energy=(x[5:7]/x[0]).tolist(),rms=np.sqrt(x[5:7]/x[0]).tolist(),
                       target_energy=(x[7:9]/x[2]).tolist(),
                       weighted_rms=np.sqrt(x[9:11]/x[0]).tolist(),
                       weighted_energy=(x[9:13]/n).tolist(),part=(x[9:13]/total).tolist())
    called=stats[1:].sum(0)
    ratio=np.sqrt((stats[0,5:7]/stats[0,0])/(called[5:7]/called[0]))
    diag={}
    # The Gram axes are (raw/Adam, original/centered); the energy fields are interleaved.
    for i,key in enumerate(ENERGIES):
        g=cross[i%2,i//2]
        contribution=np.array([g[0,0],g[1:,1:].sum(),g[0,1:].sum()+g[1:,0].sum()])
        np.testing.assert_allclose(contribution.sum(),g.sum(),atol=1.e-10,rtol=1.e-10)
        diag[key]=dict(success=contribution[0],failure=contribution[1],interaction=contribution[2],
                       total=g.sum(),second=total[i]/n)
    return dict(classes=rows,rms_ratio=ratio.tolist(),mean=diag)


def summaries(x):
    a,p,g,u,m,h=split(x)
    assert len(x)==1
    n=m[:,4]
    ordinary=binary(a[:,:,[0,1,2,4]],g,n,u)
    pool=binary(p,g,n)
    def one(base,rules):
        d={}
        for k,rule in enumerate(rules):
            d[rule]={lab:val[0,0 if lab=='mu' else k] for lab,val in base.items()}
            d[rule]['physical']=bool(0.<d[rule]['positive']<=1 and 0.<d[rule]['ess_fraction']<=1)
        return d
    gain=g[0]/n[0]
    return dict(primary=one(ordinary,RULES),sensitivity=one(pool,RULES[1:]),
                uniform_mass=u[0,1]/m[0,0],weighted_failures=a[0,1:,2].sum(),
                only=g[0,4:7].tolist(),extra_cost=(gain[0]-gain[2]),extra_saving=(gain[1]-gain[3]),
                extra_incidence=(gain[7]-gain[8]))


def table(x,record):
    a,p,g,u,m,h=split(x)
    whole=x.sum(0,keepdims=True)
    _,_,target=values(whole)
    b=target[0]
    old=metrics(m.sum(0))
    np.testing.assert_allclose(b[3,2:]/b[1,2:]-1.,old[:,0],atol=1.e-11)
    np.testing.assert_allclose(b[2,2:]/b[1,2:]-1.,old[:,1],atol=1.e-11)
    return dict(reference=int(a[:,:,0].sum()),candidates=int(p[:,:,0].sum()),
                overlap=sum(v['overlap'] for v in record['rows']),moments=class_summary(a.sum(0),record['cross']),
                objective=summaries(whole),levels={r:dict(zip(AXES,row,strict=True)) for r,row in zip(RULES,b,strict=True)})


def read(root,mode,pins):
    assert mode in ('pilot','formal') and len(pins)==4
    files={}
    cases={}
    seen=set()
    arrays=[]
    for j,law in enumerate(LAWS):
        pair=[]
        for prefix in ['mirror'+law+'76','failure'+law+'81']:
            filename=prefix+mode+'.json'
            raw=(root/filename).read_bytes()
            pin=sha256(raw).hexdigest()
            assert pin==pins[len(files)]
            files[filename]=pin
            pair.append(json.loads(raw))
        m,f=pair
        assert m['decision']==TRIAL and m['actual']==ACTIVE[j+1]
        assert m['identifier']=='fz'+str(41+j) and m['proposal_name']==law==f['table']
        assert m['version']==CODE[j+1]==f['version'] and m['mode']==mode==f['mode']
        assert m['policy']==f['policy'] and m['center']['sha']==f['center']
        assert f['mirror']==pins[2*j]
        pilot=mode=='pilot'
        k=FIRST[j+1]+(810 if pilot else 0)
        n=4 if pilot else 288
        assert m['count']==n
        assert [r['index'] for r in f['rows']]==list(range(k,k+n))
        for field in ['file','sha','initial','rng']:
            ids={r[field] for r in m['records']}
            assert len(ids)==n*2 and ids.isdisjoint(seen)
            seen.update(ids)
        array=data(f,m)
        arrays.append(array)
        assert len(array)==n
        if pilot:
            a,p,g,u,_,_=split(array)
            cases[law]=dict(reference=int(a[:,:,0].sum()),candidates=int(p[:,:,0].sum()),
                            triples=m['detail']['union'],overlap=sum(r['overlap'] for r in f['rows']))
        else:
            cases[law]=table(array,f)
    comparison=factor=None
    if mode=='formal':
        comparison=inference(*arrays)
        ten,slot=[cases[k]['objective']['primary'] for k in LAWS]
        factor=(slot['N']['mu']/ten['N']['mu'])**2
        for r in RULES:
            np.testing.assert_allclose(slot[r]['ess_rate']/ten[r]['ess_rate'],
                                       factor*ten[r]['failure']/slot[r]['failure'],rtol=1.e-12)
    return dict(mode=mode,files=files,tables=cases,estimates=comparison,mean_square_ratio=factor)


if __name__=='__main__':
    print(json.dumps(read(Path(sys.argv[1]),sys.argv[2],sys.argv[3:]),indent=1,allow_nan=False))
