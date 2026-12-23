"""Change one reset distribution at a time on frozen late-safety histories.

A draw's likelihood ratio uses only information that predates that draw.
Subsequent episodes and PPO updates are not regenerated. The ratio estimates
describe the recorded streams, not new policies or a success-rate test.
"""
from pathlib import Path
import json
import sys

import numpy as np
import torch

from cause_tilt import reference as safety_check
from joint_reset import reference as across_check
from late_reset import LATE,reference as late_check
from memory_replay import group
from online_starts import CAP,SPAN,options,propose
from risk_bands import reference as band_check,verify
from search_trial import Trial
from state_risk import digest,load


ORDER=('ordinary','hazards','latehazard','bandtotal','bytask',*LATE,'latetask','lateband')
EVENTS=('through_five','later','timeout')
THRESHOLDS=(0,1,5,16)
HALVES=(100,300,900)


def estimand(length,result,ratio,weight):
    """Sums before normalization. Equalize the step cost within each window."""
    assert length.shape==result.shape==ratio.shape==weight.shape
    assert length.ndim==1 and len(length)>0
    assert np.isin(result,[1,2,3]).all() and ((length>0)&(length<=350)).all()
    assert ((result!=2)|(length==350)).all()
    assert np.isfinite(ratio).all() and np.isfinite(weight).all()
    assert ratio.min()>0 and weight.min()>0
    cost=float(length.sum())
    raw=ratio*(cost/float(ratio@length))
    out=[cost,raw.sum()]
    safe=result==3
    for flag in (safe&(length<=5),safe&(length>5),result==2,result>1):
        r,w=raw[flag],weight[flag]
        out.extend((r.sum(),r@w,r@(w*w)))
    z=np.asarray(out)
    assert abs(z[2]+z[5]+z[8]-z[11])<1e-7
    return z


def describe(z):
    steps=z[0]
    assert steps>0
    out=dict(steps=int(steps),episodes=float(z[1]))
    for label,(n,m,s) in zip((*EVENTS,'failed'),z[2:].reshape(-1,3),strict=True):
        assert m*m<=n*s+max(1e-8,n*s*1.e-12)
        out[label]=dict(raw_per_10k=float(10000*n/steps),raw=float(n),
                        weighted=float(m),ess=float(m*m/s) if s>0 else 0.)
    return out


def counterfactual(cells,p,hist,info):
    # Layout: steps, visits, all failures, all safety, then safety after 1,5,16.
    raw=hist[300]
    def late(h,k):
        return h[:,[0,1,3+THRESHOLDS.index(k)]]
    def as_tensor(h):
        return torch.from_numpy(h)
    cell=cells.numpy()
    q={'ordinary':p}
    for name in ORDER[1:]:
        if name in LATE:
            k,mix,half=LATE[name]
            h=hist[half]
            selected=late(h,k)
            alt=late_check(cell,h[:,:4],h[:,3]-selected[:,2],name)
            v=propose(cells,as_tensor(selected),name)
            assert options(name)==(mix,32*half)
        elif name in ('hazards','latehazard'):
            h=late(raw,5 if name=='latehazard' else 0)
            v=propose(cells,as_tensor(h),name)
            alt=safety_check(cell,raw[:,:4],raw[:,3]-late(raw,5)[:,2],name)
        elif name=='bytask':
            v=propose(cells,as_tensor(raw[:,:3]),name)
            alt=across_check(cell,raw[:,:3],name)
        elif name in ('bandtotal','lateband'):
            h=late(raw,5) if name=='lateband' else raw[:,:3]
            v=propose(cells,as_tensor(h),name,info)
            alt=band_check(cell,h,'bandtotal',info)
        else:
            assert name=='latetask'
            h=np.column_stack((late(raw,5),raw[:,2]))
            v=propose(cells,as_tensor(h),name)
            alt=q['bytask']*q['latehazard']/p
        q[name]=v.numpy()
        np.testing.assert_allclose(q[name],alt,atol=1e-15,rtol=1e-12)
        assert abs(q[name].sum()-1.)<1.e-12 and (p/q[name]<=1./(1.-options(name)[0])+1.e-12).all()
    return q


def rank_trace(record,band_info):
    d=record['draw_summary']
    cells=record['slots']['cells']
    end,_,slot,length,result,bits,_=d['rows'].numpy().T
    ticks=record['ticks']
    assert ticks==32000 and length.sum()==4096*ticks and d['proposal']=='latehazard'
    start=end-length
    bounds=np.array([0,*range(SPAN+CAP,ticks+2,SPAN)])
    assert bounds.tolist()==d['boundaries'] and len(bounds)==20
    ver=np.searchsorted(bounds,start,side='right')-1
    assert np.array_equal(np.bincount(ver).cumsum(),d['limits'][1:])
    laws=d['laws'].numpy()
    p=laws[0]
    task=cells.numpy().astype(int)%5
    np.testing.assert_allclose(p,.2/np.bincount(task)[task],atol=1e-15,rtol=0.)
    actual=laws[ver,slot]
    np.testing.assert_array_equal((p[slot]/actual).astype(np.float32),bits.view(np.float32))
    hist={half:np.zeros((len(cells),7)) for half in HALVES}
    fitted=np.zeros(4,dtype=np.int64)
    totals={m:np.zeros(14) for m in ORDER}
    rows=[]
    for j,boundary in enumerate(bounds[1:],start=1):
        fit=(start>=(j-1)*SPAN)&(start<j*SPAN)
        assert (end[fit]<boundary).all() and (result[fit]>0).all()
        terms=group(slot[fit],length[fit],result[fit],len(p))
        late=np.stack([np.bincount(slot[fit],(result[fit]==3)&(length[fit]>k),minlength=len(p))
                       for k in THRESHOLDS],axis=1)
        fitted+=late.sum(0).astype(int)
        batch=np.column_stack((terms,late))
        for half,h in hist.items():
            h*=2.**(-50./half)
            h+=batch
        table=counterfactual(cells,p,hist,band_info)
        np.testing.assert_allclose(laws[j],table['latehazard'],rtol=1e-12,atol=1e-15)
        mask=(ver==j)&(start<=ticks-CAP)
        assert mask.any() and (start[mask]>=boundary).all() and (result[mask]>0).all()
        slots=slot[mask]
        measures={}
        for m,q in table.items():
            issued=q[slots]
            ratio=issued/actual[mask]
            weight=p[slots]/issued
            totals[m]+=estimand(length[mask],result[mask],ratio,weight)
            measures[m]=dict(tv=float(.5*np.abs(q-laws[j]).sum()),rj45=float(q[task==4].sum()),
                             max_weight=float((p/q).max()),max_ratio=float((q/p).max()))
        rows.append(dict(first=int(boundary),starts=int(mask.sum()),measures=measures))
    return rows,totals,fitted


def run(root):
    review=root/'transport50'/'review'
    def train(w,name):
        d=json.loads((Path(__file__).parent/f'develop{w}.json').read_bytes())
        t=Trial(name,66,1000)
        f=review/(t.stem+'.json')
        assert digest(f)==d['training'][name]['training']
        return t,json.loads(f.read_bytes())['ranks']
    t,workers=train(12,'latehazard')
    b,ref=train(9,'bandtotal')
    stamps=[]
    all_rows=[]
    pooled={m:np.zeros(14) for m in ORDER}
    counts=np.zeros(4,dtype=np.int64)
    for seed,u,v in zip(t.seeds,workers,ref,strict=True):
        assert u['seed']==v['seed']==seed
        for key in ('bank','initial','material'):
            assert u[key]==v[key]
        def stream(trial,sub,expected):
            path=trial.folder(review/sub/'target20')/f'control-{seed}.pt'
            assert digest(path)==expected['record']
            r=load(path)
            assert r['bank']==expected['bank'] and r['ticks']==32000
            return r
        x=stream(t,'lateSlots12',u)
        z=stream(b,'bandSlots53',v)
        cells=x['slots']['cells']
        assert torch.equal(cells,z['slots']['cells'])
        info=z['draw_summary']['band_info']
        cert=verify(root/'rollouts',info,cells,b.name,u['bank'],seed)
        rows,sums,fit=rank_trace(x,info)
        stamps.append(dict(seed=seed,band_record=v['record'],base=u['record'],bank=u['bank'],
                           group_sha=cert['group_sha'],max_error=cert['score_error']))
        counts+=fit
        for m in ORDER:
            pooled[m]+=sums[m]
        all_rows.extend(rows)
    assert len(all_rows)==38
    sizes=[r['starts'] for r in all_rows]
    report={}
    for m,z in pooled.items():
        def vals(k):
            return [r['measures'][m][k] for r in all_rows]
        report[m]=dict(tv=float(np.mean(vals('tv'))),tv_weighted=float(np.average(vals('tv'),weights=sizes)),
                       mean_rj45=float(np.average(vals('rj45'),weights=sizes)),
                       max_weight=max(vals('max_weight')),max_ratio=max(vals('max_ratio')),
                       projection=describe(z))
    assert abs(report['latehazard']['projection']['episodes']-sum(sizes))<1.e-5
    return dict(diagnostic_only=True,source='latehazard',steps_per_cohort=SPAN,complete_after=CAP,
                workers=stamps,cutoffs=list(THRESHOLDS),retained=counts.tolist(),
                windows=len(all_rows),eligible=sum(sizes),summary=report)


if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
