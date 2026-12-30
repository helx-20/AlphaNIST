"""Read-only audit on the 73 historical all-loss training slots. No evaluation examples."""
from pathlib import Path
import sys,json,hashlib
import numpy as np

TAGS=('P','D','A')
HIST=['steps','finish','fail','safety','force','force1','force5','safety5']
KEY=['finish','fail','safety','timeout','steps','terminal_weight','terminal_square']


def get(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def flow(stats,ix):
    assert stats.shape[0]==2 and stats.shape[2]==len(ix)
    out={}
    for k,r in [('normal',stats[0]),('retry',stats[1]),('both',stats.sum(0))]:
        a=r[:,ix]
        z={key:float(v) if key.startswith('terminal') else int(v) for key,v in zip(KEY,a.sum(1),strict=True)}
        z['won']=int((a[0]>a[1]).sum())
        z['ok']=z['finish']-z['fail']
        assert z['fail']==z['safety']+z['timeout'] and z['ok']>=0
        out[k]=z
    return out


def audit(folder):
    ref=get(Path('caseMotion119exposure.json'))
    m=folder/'motion.dat'
    h=folder/'mech.dat'
    claims=get(Path('caseTrain119exposure.json'))
    assert digest(m)==ref['mask'] and digest(h)==claims['mechanical']
    force=np.fromfile(h,dtype=np.uint8)
    step=np.fromfile(m,dtype=np.uint8)
    assert len(force)==len(step)==262144 and max(force.max(),step.max())<=15
    total={}
    proof={}
    data={}
    for tag in TAGS:
        z=0
        for seed in [80,82,84,86]:
            path=folder/'entries'/f'{tag}{seed}.npz'
            assert ref['inputs'][path.name]==digest(path)
            proof[path.name]=digest(path)
            with np.load(path,allow_pickle=False) as f:
                if tag=='P' and seed==80:
                    col=f['fields'].tolist()
                    src=f['h']
                    c=f['c']
                assert col==f['fields'].tolist()
                np.testing.assert_array_equal(src,f['h'])
                np.testing.assert_array_equal(c,f['c'])
                z=z+f['stats'][:,[col.index(n) for n in KEY]]
        assert (z[:,0]>=z[:,1]).all() and (z[:,1]==z[:,2]+z[:,3]).all()
        total[tag]=flow(z,np.ones(len(step),bool))
        for k,v in ref['rows']['total'][tag]['both'].items():
            if k in KEY:
                assert np.isclose(total[tag]['both'][k],v)
        data[tag]=z
    n,f=src[:,1],src[:,2]
    assert n.min()>=2 and np.all(n>=f)
    lost=n==f
    win=np.stack([(z[:,0]>z[:,1]).any(0) for z in data.values()],1)
    found=win.any(1)
    z0=(step==15)&lost
    z1=(force==15)&lost
    z2=(step!=15)&(step!=0)&lost
    z3=lost&~z0&~z1&~z2
    assert not (force[lost&(force!=15)]>0).any()
    assert np.array_equal(sum(p.astype(int) for p in (z0,z1,z2,z3)),lost.astype(int))
    assert [p.sum() for p in (z0,z1,z2,z3)]==[53,10,2,8]
    def stats(mask):
        return dict(n=int(mask.sum()),hist=src[mask].sum(0).tolist(),
                    tasks=np.bincount(c[mask]%5,minlength=5).tolist(),won=int(found[mask].sum()),
                    **{t:flow(data[t],mask) for t in TAGS})
    subsets=dict(edge=z0,force=z1,some=z2,other=z3,lost=lost)
    result={}
    for label,x in subsets.items():
        for end,flt in [('',x),('_found',x&found),('_never',x&~found)]:
            result[label+end]=stats(flt)
    def checks(name,parts):
        for tag in TAGS:
            for k in ('both','normal','retry'):
                for f in (*KEY,'ok','won'):
                    a=result[name][tag][k][f]
                    b=sum(result[t][tag][k][f] for t in parts)
                    assert np.isclose(a,b,rtol=2.e-12,atol=2.e-10)
    for name in subsets:
        checks(name,[name+'_found',name+'_never'])
    for end in ('','_never','_found'):
        checks('lost'+end,[a+end for a in list(subsets)[:-1]])
    assert result['lost_never']['n']==67 and result['edge_never']['n']==49
    for tag in TAGS:
        for name,old in [('lost','lost'),('edge','all4_lost')]:
            for k in KEY:
                assert np.isclose(result[name][tag]['both'][k],ref['rows'][old][tag]['both'][k])
    rows={}
    for j,i in enumerate(np.flatnonzero(lost)):
        a=next(k for k,p in subsets.items() if p[i])
        rows['H%02d'%(j+1)]=dict(task=int(c[i]%5),label=int(c[i]//5),group=a,hold=int(force[i]),
            motion=int(step[i]),history=src[i].tolist(),won=win[i].tolist(),
            events={k:v[:,:,i].tolist() for k,v in data.items()})
    return dict(mechanical_source=digest(Path('caseTrain119exposure.json')),tags=TAGS,history=HIST,key=KEY,arms=['normal','retry'],proof=proof,edge=digest(m),force=digest(h),
       source=digest(Path('caseMotion119exposure.json')),total=total,subsets=result,rows=rows)


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),sort_keys=True,allow_nan=False))
