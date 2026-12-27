"""Fixed paired denominators and simultaneous error bars across the two independent holdouts."""
import json,sys
from pathlib import Path
import numpy as np
from sensitivity_read import ACT,SOURCE,PLAN,WIDTH,digest,receipt
from sensitivity_select import CHOICE,approved
from sensitivity_model import batch_index,checking
from sensitivity_eval import FIELDS,PICK,RULES,LIMIT,STAGES

KEYS=('information','frozen','uniform','early','interior','late','per_pick','vs_risk','vs_random',
      'rate_vs_risk','direct','direct_vs_risk')
PARTS=('hold','check')
N=10000
SEED=8801


def vector(row):
    out=[row[k] for k in FIELDS]
    for rule in RULES:
        out.extend(row[rule][k] for k in PICK)
    return np.array(out,dtype=np.float64)


def calculate(matrix):
    """Rows contain sums, not averages of card, age, risk or length-normalized ratios."""
    n,f,w,wf,g,old,wg,early,middle,late,na,la,a,ad,nr,lr,r,rd,nz,lz,z,zd=matrix.T
    assert (n>f).all() and (f>0).all() and (w>wf).all() and (wf>0).all()
    assert (na>0).all() and (nr>0).all() and (nz>0).all()
    assert (la>=na).all() and (lr>=nr).all() and (lz>=nz).all()
    mass=f*(1.-f/n)
    wmass=wf*(1.-wf/w)
    block=np.stack((g/mass,old/mass,wg/wmass,early/mass,middle/mass,late/mass,
                    a/na,a/na-r/nr,a/na-z/nz,1000.*(a/la-r/lr),ad/na,ad/na-rd/nr),axis=1)
    assert np.isfinite(block).all() and block.shape==(len(matrix),len(KEYS))
    np.testing.assert_allclose(block[:,0],block[:,3:6].sum(1),rtol=1.e-10,atol=1.e-11)
    return block


def draw_rows(x,rng,n=N):
    assert x.ndim==2 and x.shape[1]==22 and x.shape[0]>=2
    selected=rng.integers(len(x),size=(n,len(x)))
    counts=np.zeros((n,len(x)),dtype=np.int64)
    np.add.at(counts,(np.arange(n)[:,None],selected),1)
    return calculate(counts@x)


def joint(matrices,n=N,seed=SEED):
    rng=np.random.default_rng(seed)
    est=np.concatenate([calculate(matrices[k].sum(axis=0,keepdims=True))[0] for k in PARTS])
    boot=np.concatenate([draw_rows(matrices[k],rng,n) for k in PARTS],axis=1)
    sd=boot.std(axis=0,ddof=1)
    valid=(sd>0.)&(np.ptp(boot,axis=0)>0.)
    diff=np.abs(boot[:,valid]-est[valid])/sd[valid]
    critical=float(np.quantile(diff.max(axis=1),.95)) if valid.any() else 0.
    rows={}
    for j,k in enumerate(PARTS):
        rows[k]={}
        for i,key in enumerate(KEYS):
            u=len(KEYS)*j+i
            lo,hi=(float(est[u]-critical*sd[u]),float(est[u]+critical*sd[u])) if valid[u] else (None,None)
            rows[k][key]=dict(estimate=float(est[u]),se=float(sd[u]) if valid[u] else None,lo=lo,hi=hi)
    return dict(draws=n,seed=seed,critical=critical,count=2*len(KEYS),valid=int(valid.sum()),parts=rows)


def decision(result):
    def positive(keys):
        return all(a[k]['lo'] is not None and a[k]['lo']>0 for a in
                   (result['parts'][s] for s in PARTS) for k in keys)
    return dict(replicated=positive(('information',)),advance=positive(('per_pick','vs_risk','rate_vs_risk')))


def inspect_card(row,meta):
    assert (row['rank'],row['i'],row['raw'])==(meta['rank'],meta['i'],meta['raw'])
    assert row['n']==WIDTH and row['steps']==meta['rows'] and 0<=row['fail']<=WIDTH
    assert 0.<row['w']<=2.097*WIDTH and 0.<=row['wfail']<=row['w']
    assert min(row[k] for k in ('forecast','power','raw_loss','state'))>=0
    assert abs(row['g']-row['start']-row['middle']-row['late'])<1.e-9
    tasks=np.array(row['task'])
    assert tasks.shape==(5,3) and (tasks[:,:2]>=0).all() and (tasks[:,0]>=tasks[:,1]).all()
    np.testing.assert_allclose(tasks.sum(0),[WIDTH,row['fail'],row['g']],rtol=1.e-10,atol=1.e-10)
    for rule in RULES:
        r=row[rule]
        assert 0<=r['fail']<=r['n']<=LIMIT*len(STAGES)
        assert r['n']<=r['windows']<=r['n']*8 and r['windows']<=r['length']<=342*r['n']
        assert 8*r['n']<=r['time']<=128*r['n']
        assert min(r[k] for k in ('forecast','actual_h2','power','state_residual','direct_residual'))>=0.
        assert abs(r['direct']-r['state_residual']+r['direct_residual'])<1.e-9
    assert len(row['matches'])==2
    for a,r in zip(row['matches'],RULES[1:],strict=True):
        assert 0<=a<=min(row['action']['n'],row[r]['n'])
    assert np.isfinite(vector(row)).all()


def read(w,part,ix,stamp,sha,meta):
    f=w/f'sensitivity{part.capitalize()}88r2.json'
    doc=json.loads(f.read_bytes())
    assert (doc['part'],doc['policy'],doc['source'],doc['plan'],doc['input'])==(part,ACT,SOURCE,PLAN,stamp)
    assert doc['choice']==sha and (doc['model'],doc['bundle'])==(meta['choice']['name'],meta['bundle'])
    assert doc['operator']==digest(Path(__file__).with_name('sensitivity_eval.py'))
    rows=doc['rows']
    assert len(rows)==128
    for card,original in zip(rows,ix['records'],strict=True):
        inspect_card(card,original)
    matrix=np.stack([vector(a) for a in rows],0).reshape(64,2,22).sum(1)
    assert matrix[:,0].sum()==ix['n'] and matrix[:,1].sum()==sum(ix['totals'][1:])
    detail={k:sum(z[k] for z in rows) for k in (*FIELDS,'steps','raw_loss','state','forecast','power','sum_h','globalH')}
    detail['task']=np.array([a['task'] for a in rows]).sum(0).tolist()
    for rule in RULES:
        detail[rule]={k:sum(a[rule][k] for a in rows) for k in rows[0][rule]}
    detail['matches']=np.array([a['matches'] for a in rows]).sum(0).tolist()
    return matrix,detail,digest(f)


def build(w,sha):
    chosen,_,_=approved(w,sha,'cpu')
    ix={};stamps={}
    for name in ('first','second','select',*PARTS):
        ix[name],stamps[name]=batch_index(w,name)
        if name not in PARTS:
            assert stamps[name]==chosen['indices'][name]
    checking(ix,stamps)
    assert digest(w/'sensitivityScale88.json')==chosen['scale']
    matrices={};detail={};files={}
    for part in PARTS:
        matrices[part],detail[part],files[part]=read(w,part,ix[part],stamps[part],sha,chosen)
    result=joint(matrices)
    return dict(analysis=digest(Path(__file__)),seal=sha,choice=chosen['choice'],index=stamps,files=files,
                detail=detail,joint=result,decision=decision(result),plan=PLAN)


if __name__=='__main__':
    assert len(sys.argv)==2
    w=Path.cwd()
    out=build(w,sys.argv[1])
    print('SENSITIVITY',receipt(w/'sensitivityResult88.json',out),out['decision'],out['joint']['critical'])
    for p in PARTS:
        for k,r in out['joint']['parts'][p].items():
            print(p,k,r['estimate'],r['lo'],r['hi'])
