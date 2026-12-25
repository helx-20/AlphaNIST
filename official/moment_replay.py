"""Recover reference episodes only. Candidate scores and branch outcomes are not fitted here."""
from pathlib import Path
import json,sys
import numpy as np
import torch
from stream_read import (inputs,locate,sha,unit,check,BANK,parent_risk,REFERENCE,score_table,
                         POLICY,LAW,RISK,NETS,PIN,END,FIRST,STOP,REF)
from stream_evidence import reference
from moment_law import propose,inventory,NAMES
from moment_stats import pack,analyze,concentrations,estimates

SOURCES=(('stream76formal',20,12100,'2330a66d39d2cee3b86f6182212f7316234bdf3605ed4c42dc46421d497c5fe7'),
         ('trial76formal',23,13100,'f3467e158e79ff3df5007d1a64d64eda5eb5d32793a7481ca5a5e8d3e4e56785'),
         ('capacity76formal',27,15100,'a119813d937039a4765e0d3ba59cd3e982e972f934d8a5366461374a94da3a6f'))
HASHES=('029aea8d4fe76319556c8e02aabc8dac45ef4beb7ebfff2de73914f439cbbd0a','8fc39ccbd098bc354e31af653f437e89cdedb2fe27ace21436072d48aec8fff8')


def law_and_features(root,work):
    material,seen,law,_=inputs(root,work)
    bank=check(root,BANK)['cells']
    p,q=score_table(bank,parent_risk(root,'growplain',REFERENCE)['scores'])
    np.testing.assert_array_equal(law[1],(p/q).float().numpy())
    np.testing.assert_array_equal(law[2],bank.numpy()%5)
    assert q.shape==p.shape==(262144,) and (FIRST,STOP,END,REF)==(352,416,768,256)
    return material,seen,law,p.numpy(),q.numpy()


def read_all(jobs,d,s,material,seen,law,starts):
    name,version,beg,code=s
    assert d['mode']=='formal' and d['count']==288 and d['version']==code
    assert [d[k] for k in ('policy','table','risk','nets','pin')]==[POLICY,LAW,RISK,NETS,PIN]
    assert d['window']==[FIRST,STOP] and d['horizon']==END and len(d['measure'])==288
    assert len(d['records'])==576
    data={k:[] for k in ('slot','steps','weight','values','block')}
    for a,part in enumerate(('First','Second','Third')):
        folder,cards=locate(jobs,'Judge',part,96,'fz'+str(version),code)
        for b in range(a*96,(a+1)*96):
            check=[]
            for rank in (0,1):
                r,y,j,rec=unit(folder,beg+b,rank,'judge',law,material,seen,cards)
                meta=d['records'][b*2+rank]
                assert all(meta[k]==v for k,v in rec.items())
                assert meta['reference']==r['refs'] and r['center']==d['center']['sha']
                assert r['initial'] not in starts
                starts.add(r['initial'])
                z=y['reference']
                check.append(reference(r,z,j))
                for key in data:
                    val=np.full(r['refs'],b,np.int64) if key=='block' else z[key].numpy().copy()
                    assert len(val)==r['refs']
                    data[key].append(val)
            np.testing.assert_allclose(np.sum(check,axis=0),d['measure'][b][:4],rtol=2.e-12,atol=1.e-10)
        print('audited',name,part,file=sys.stderr,flush=True)
    out={k:np.concatenate(v,axis=0) for k,v in data.items()}
    assert len(out['slot'])==d['detail']['reference']
    return out


def run(jobs,root,work,mode,last):
    assert mode in ('fit','review','both')
    hashes=HASHES+((last,) if mode=='both' else ())
    material,seen,law,p,q=law_and_features(root,work)
    result={}
    basis={}
    starts=set()
    for j,s in enumerate(SOURCES[:('fit','review','both').index(mode)+1]):
        file=work/(s[0]+'.json')
        assert sha(file)==hashes[j]
        obj=json.loads(file.read_bytes())
        for k in ('policy','material','nets','risk','table','center','pin','window','horizon'):
            assert obj[k]==basis.setdefault(k,obj[k])
        z=read_all(jobs,obj,s,material,seen,law,starts)
        if j==0:
            bins,x,model=propose(q,z['slot'],z['steps'],z['values'][:,0])
            meta=inventory(x,p,law[2])
        t=pack(z,x,288)
        np.testing.assert_allclose(t[:,:4],np.array(obj['measure'])[:,:4],rtol=1.e-11,atol=1.e-10)
        means,v,_,ok=estimates(t.sum(0,keepdims=True))
        assert ok.all() and np.allclose(means[0,0],obj['detail']['mean'][:3],rtol=1.e-11)
        if j==0:
            assert np.isclose(v[0,3,0],model['solution']['objective'],rtol=1.e-11)
        rec=dict(file=file.name,sha=hashes[j],n=int(t[:,0].sum()),distinct=len(np.unique(z['slot'])),
                 totals=t.tolist(),influence=concentrations(z,x,bins))
        if j:
            rec['comparison']=analyze(t)
        result[('fit','review','holdout')[j]]=rec
        assert len(starts)==576*(j+1)
    eligible=None if mode!='both' else all(result[s]['comparison']['passed'] for s in ('review','holdout'))
    return dict(mode=mode,policy=POLICY,table=LAW,center=basis['center']['sha'],names=list(NAMES),
                size=len(q),start_digests=len(starts),model=model,inventory=meta,data=result,candidate=eligible)


if __name__=='__main__':
    torch.set_num_threads(2)
    mode=sys.argv[4]
    last=sys.argv[5] if mode=='both' else ''
    assert len(sys.argv)==(6 if mode=='both' else 5)
    print(json.dumps(run(*map(Path,sys.argv[1:4]),mode,last),indent=2,allow_nan=False))
