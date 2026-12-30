"""Do repeatable alerts, missed overlaps and rejections concern the same starts? Post-hoc only."""
from pathlib import Path
import sys,json,hashlib,numpy as np,torch
from case_accept_check import verify,totals,collect,read,screen,digest,HERE,value
from case_gate_code import flags,KEYS


def codebook(meas,depth,warn):
    slot=meas['slot']
    n=len(depth)
    count=np.bincount(slot,minlength=n)
    touched=count>0
    passed=meas['ok']
    fails=np.zeros((n,3),int)
    np.add.at(fails,slot,~passed)
    flip=((fails>0)&(fails<count[:,None])).any(1)
    hold=(depth[:,0]>.5).any(1)
    base=(depth[:,1]>2).any(1)
    same=(depth.min(1)>0).any(1)
    bits=[*(fails>0).T,flip,hold,base,same,warn]
    assert len(bits)==len(KEYS)
    code=np.packbits(np.stack(bits,1),axis=1,bitorder='little')[:,0]
    assert np.array_equal(code.astype(int),sum(v*(1<<i) for i,v in enumerate(bits)))
    gp=flags(code)
    assert int(gp['any'].sum())==totals(meas)['any_rejected']
    crossing=(~passed)[:,:2]
    near=-(meas['gap']+np.array([.5,2],np.float32))
    np.testing.assert_array_equal(near>0,crossing)
    def xat(idx):
        return [(int((m>0).sum()),int((m>.02).sum()),float(m.max())) for m in near[idx].T]
    return code,touched,dict(by_mode=((~passed).sum(0)),different=((fails>0)&(fails<count[:,None])).sum(0),
        change=int(flip.sum()),trials=len(slot),depth=xat(np.ones(len(slot),bool)),
        failing=xat(warn[slot]) if warn[slot].any() else None)


def summarize(c,code,touched,marks,ref):
    def summary(mask):
        v=np.array([mask.sum(),*(m[mask].sum() for m in marks.values())],int)
        return v
    gp=flags(code)
    out={}
    for k,g in gp.items():
        mask=g&touched
        line=summary(mask)
        by_task=np.array([summary(mask&(c%5==j)) for j in range(5)])
        assert (line==by_task.sum(0)).all()
        out[k]=dict(n=line,by_task=by_task)
    for k in ('total','same'):
        np.testing.assert_array_equal(out[k]['n'],ref['levels']['0.0'][k][0])
    assert (out['passed']['n']+out['any']['n']==out['total']['n']).all()
    assert (out['warn_pass']['n']+out['warn_any']['n']==out['warn']['n']).all()
    return dict(rows=out,fields=['slots']+list(marks),bins=np.bincount(code[touched],minlength=256))


def training(root,ge,acc,ref,mask,raw):
    s,c,sub=acc
    d,prior,b=read(root,'formal','b')
    np.testing.assert_array_equal(b['state'].numpy(),s)
    np.testing.assert_array_equal(b['cells'].numpy(),c)
    assert prior==raw['mechanical']
    force=np.stack([x['y'][:,2] for x in d],1).sum(1)
    speed=np.stack([x['y'][:,1] for x in d],1).sum(1)
    depth=screen(s,c,ge)
    code,touched,details=codebook(sub,depth,force>0)
    assert touched.all() and len(code)==262144
    marks=dict(any=force>0,all4=force==4,alerts=force,velocity=speed>0)
    summary=summarize(c,code,touched,marks,ref)
    if not mask.exists():
        with mask.open('xb') as out:
            out.write(code.tobytes())
    assert mask.read_bytes()==code.tobytes()
    return dict(details=details,mask=digest(mask),**summary)


def evaluation(root,ge,acc,ref,raw):
    z,prior=collect(root)
    assert raw['episodes']==prior
    s,c=[np.concatenate([row[j] for row in acc]) for j in range(2)]
    g=z['slotid'].ravel()
    a=z['a'].reshape(-1,14)
    n=z['n'].reshape(-1,14)
    b=[r[2] for r in acc]
    sub={key:np.concatenate([m[key]+8192*j if key=='slot' else m[key] for j,m in enumerate(b)]) for key in b[0]}
    np.testing.assert_array_equal(g,sub['slot'])
    count=lambda mask:np.bincount(g[mask],minlength=len(c))
    first=(a[:,6]==1)&(n[:,6]==1)
    warning=count(first)>0
    code,touched,details=codebook(sub,screen(s,c,ge),warning)
    marks=dict(attempts=np.bincount(g,minlength=len(c)),first=count(first),first_slots=warning,
        fail=count(a[:,6]>0),ever_won=count(a[:,6]==0)>0,never_won=count((a==0).any(1))==0)
    summary=summarize(c,code,touched,marks,ref)
    rej=~sub['ok'].all(1)
    return dict(details=details,attempts=dict(rejected=int(rej.sum()),failed=int((rej&(a[:,6]>0)).sum()),
          first=int((rej&first).sum()),oob=int((rej&(a[:,6]==2)).sum())),**summary)


def run(root,lab,mask):
    f=HERE/'caseAccept119formal.json'
    m=HERE/'casePads119.json'
    raw=json.loads(f.read_bytes())
    pads=json.loads(m.read_bytes())
    proof,ge,d,_=verify(root,lab,'formal','a')
    assert raw['proof']==value(proof)
    assert raw['groups']==value([totals(v) for s,c,v in d])
    return value(dict(accept=digest(f),mesh=digest(m),keys=KEYS,
      training=training(root,ge,d[0],pads['training']['report'],mask,raw),
      evaluation=evaluation(root,ge,d[1:],pads['evaluation']['report'],raw)))


if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(run(*map(Path,sys.argv[1:])),sort_keys=True,allow_nan=False))
