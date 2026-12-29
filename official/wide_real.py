"""Read unmodified online logs only. Controls/copies and every tally must agree with receipts."""
from pathlib import Path
import sys,json
import numpy as np

import fresh_read as f
from wide_coverage import aggregate

NAMES_BY_END={88:{'V':'Widebag','VR':'Wideback'},92:{'V':'Widefresh','VR':'Widestay'}}
DIGEST='a30addaed4d8f3aeb1ffe029ef1a9f6a912ebf7c3a0df49c9ec33f89e4cfe2d3'


def cert(k,m,task,base):
    assert k in (88,92) and m in ('V','VR','M','MR')
    if m in ('M','MR'):
        return (*f.receipts(k,m),base)
    here,tag,stamp='wide97starts.json','widebag',DIGEST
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
        assert all(('recovery' in row)==(m=='VR') for row in r['ranks'])
        assert r['reference'].get('recovery')==(name.lower() if m=='VR' else None)
        parent=r['model']['sha']
    return r,inputs,copies


def run(root,k,m):
    folder=root/'target20/search'
    task,group,old,p=f.setup(folder)
    receipt,inputs,copies=cert(k,m,task,old)
    path=folder/receipt['stem']
    logs=[f.controls(path,r) for r in receipt['ranks']]
    cnt=sum(a[-1] for a in logs)
    assert cnt.shape==(f.LAST+1,) and cnt.min()>0
    ranks=[]
    code={'MR':'MR','VR':'MR','M':'M','V':'M'}[m]
    pieces=[]
    for row,(log,resets,_) in zip(receipt['ranks'],logs,strict=True):
        def sink(key,t,ids,bins,anchors,j,d,y,w,all_at):
            assert np.array_equal(resets[j,1],d['slot'])
            assert np.array_equal(d['prior'],anchors[j])
            keep=t[j]<=f.LAST
            assert np.array_equal(keep,j<len(y))
            start=t[j[keep]]
            r=d['prior'][keep]>0
            early=(d['safety'][keep]>0)&(d['length'][keep]<=8)
            assert np.count_nonzero(~r&early)==np.count_nonzero(y==1)
            assert np.count_nonzero(~r)==np.count_nonzero(y)
            pieces.append(dict(slot=d['slot'][keep],second=start>f.HALF,early=early,restarted=r,
                               raw=d['raw'][keep],loss=d['loss'][keep]))
        values,info=f.one(path,row,log,resets,task,group,copies,p,cnt,code,sink)
        assert int(values[0,...,2].sum())==info['fresh_failures']
        ranks.append(info)
    assert len(pieces)==2
    rows={x:np.concatenate([u[x] for u in pieces]) for x in pieces[0]}
    result=aggregate(task,rows)
    assert result[-1]['cells']['fresh']['all']['failures']==sum(i['fresh_failures'] for i in ranks)
    return dict(age=k,arm=m,inputs=inputs,ranks=ranks,end=f.LAST,split=f.HALF,rows=result)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3]),allow_nan=False,indent=2))
