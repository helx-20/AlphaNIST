"""Read unmodified online logs only. Controls/copies and every tally must agree with receipts."""
from pathlib import Path
import sys,json
import numpy as np
import torch

import fresh_read as f
from force_bounds import measure,UNITS,NAMES,CLOCK

NAMES_BY_END={88:{'C':'Forcebag','CR':'Forceback','B':'Touchback'},
              92:{'C':'Forcefresh','CR':'Forcestay'}}
TABLES={'C':('force105starts.json','forcebag','07ade6267827f80fd615aac5395c9c9f5976374a311e66a8141304009806be1f'),
        'B':('touch105starts.json','touchbag','886adf2788c29e617e7fcf66d7c31376ec2b2b75fb1649126845d05c9215560b')}


def cert(k,m,task,base):
    if m in f.CODES:
        return (*f.receipts(k,m),base)
    key='C' if m=='CR' else m
    here,tag,stamp=TABLES[key]
    assert f.digest(Path(here))==stamp
    z=json.loads(Path(here).read_bytes())
    copies=np.array(z['copies'])
    assert z['tag']==tag and z['actor']==f.PARENT and z['bank']==f.BANK
    assert copies.shape==base.shape and np.all(copies>=1) and f.signature(copies)==z['array']
    assert np.array_equal(np.bincount(task,weights=copies),2*np.bincount(task))
    inputs={here:stamp}
    parent=f.PARENT
    for a in range(88,k+1,4):
        seed=80+(a-88)//2
        name=NAMES_BY_END[a][m]
        stem=name+f'GrowplainS{seed}U4000'
        p=Path(stem+'.json')
        inputs[p.name]=f.digest(p)
        r=json.loads(p.read_bytes())
        assert r['stem']==stem and r['age']==a*1000 and r['parent']==parent
        assert r['method']=='growplain' and r['arm']=='control' and r['bank']==f.BANK
        assert r['entropy_on']==r['updates']==4000 and r['solver_faults']==r['entropy_off']==0
        assert r['ticks']==f.TICKS and r['total']['steps']==f.TICKS*f.WIDTH*2
        assert r['reference']['dataset']==tag and r['reference']['copies']==stamp
        assert [row['seed'] for row in r['ranks']]==[seed,seed+1]
        assert all(('recovery' in row)==(m!='C') for row in r['ranks'])
        parent=r['model']['sha']
    return r,inputs,copies


def code(m):
    return {'C':'M','CR':'MR','B':'MR'}.get(m,m)


def run(root,k,m):
    assert k in (88,92) and (m in f.CODES or m in NAMES_BY_END[k])
    folder=root/'target20/search'
    task,group,old,p=f.setup(folder)
    receipt,inputs,copies=cert(k,m,task,old)
    path=folder/receipt['stem']
    logs=[f.controls(path,r) for r in receipt['ranks']]
    cnt=sum(a[-1] for a in logs)
    assert cnt.shape==(f.LAST+1,) and cnt.min()>0
    ranks=[]
    sums=[]
    unweighted=[]
    for row,(log,resets,_) in zip(receipt['ranks'],logs,strict=True):
        record=log['slots']
        assert list(record['fields'])==[
                                  'steps','completed','failed','safety','contact','contact_on_first',
                                  'contact_in_five','failed_in_five']
        ledger=record['counts'][1].numpy().astype(np.int64)
        def sink(key,t,ids,bins,anchors,j,d,y,w,all_at):
            np.testing.assert_array_equal(resets[j,1],d['slot'])
            assert np.array_equal(anchors[j],d['prior'])
            take=j<len(w)
            w0=np.ones(len(j))
            w0[take]=w[j[take]]
            w0[~take&(d['prior']>0)]=0.
            # Late starts retain their membership but have zero coefficients in all endpoints.
            b=take.astype(float)*10000/int(cnt.sum())
            z=np.zeros(len(j))
            z[take]=(10000/len(cnt))/all_at[t[j[take]]]
            v,exact=measure(d,ledger,task,d['prior'],w0,b,z)
            assert exact[0].sum()==row['safety'] and exact[1].sum()==ledger[:,4].sum()
            sums.append(v)
            unweighted.append(exact)
        result,info=f.one(path,row,log,resets,task,group,copies,p,cnt,code(m),sink)
        assert info['seed']==row['seed'] and ledger[:,1].sum()==row['completed']
        info['mass']=[float(a[...,3].sum()) for a in result]
        ranks.append(info)
    values=sum(sums)
    full=sum(unweighted)
    assert values.shape==(2,4,5,3,4) and full.shape==(2,5,3)
    denominators=[int(cnt.sum()),len(cnt)]
    assert len(sums)==2 and denominators[0]==sum(x['draws'] for x in ranks)
    assert full[0].sum()==sum(x['safety'] for x in receipt['ranks'])
    return dict(arm=m,at=k,inputs=inputs,actor=receipt['model']['sha'],copies=f.signature(copies),
                clock=CLOCK,units=UNITS,methods=NAMES,columns=['fail','safety','contact_lower','contact_upper'],
                full=['safety','contact'],counts=full.astype(np.int64).tolist(),steps=f.TICKS*f.WIDTH*2,
                denominator=denominators,ranks=ranks,per_ten_thousand=values.tolist())


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3]),allow_nan=False,indent=2))
