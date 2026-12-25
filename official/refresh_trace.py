"""Read-only diagnostic of CPU refresh repeatability. Run inside the pinned price verifier."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import torch

import flow_fit
from flow_proof import samples
from flow_paths import schedule
from flow_hook import rescore
from pool_catalog import check,score_table,location
from pool_runtime import BANK
from more_plan import REFERENCE,SEEDS
from grow_source import parent_risk
from refresh_fit import signature
from search_trial import Trial
from state_risk import digest,load


def checksum(t):
    return sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()


def observe(model,files,c):
    """Buffer copies during the loop and hash them only after the training call returns."""
    step=torch.optim.Adam.step
    # At most 952 minibatches. Reserve all pages before loading the input tensors.
    params=[v for k,v in model.items() if k not in ('mu','sd')]
    assert len(params)==6 and sum(x.numel() for x in params)<150000
    rows=[]
    snapshots={k:[torch.empty((952,*v.shape),dtype=v.dtype).zero_() for v in params]
               for k in ('grad','exp_avg','exp_avg_sq','param')}
    def measured(opt,*args,**kwargs):
        assert not args and not kwargs and len(opt.param_groups)==1
        frame=sys._getframe(1)
        if frame.f_code.co_name=='wrapper' and frame.f_globals['__name__']=='torch.optim.optimizer':
            frame=frame.f_back
        assert frame.f_code.co_name=='train' and frame.f_globals['__name__']=='flow_fit'
        values=frame.f_locals
        row={k:values[k].detach().clone() for k in ('batch','logits','ce','loss')}
        del frame,values
        ps=opt.param_groups[0]['params']
        i=len(rows)
        # Adam does not mutate .grad. Save the gradients at entry for the first divergent step.
        for dst,t in zip(snapshots['grad'],ps,strict=True):
            dst[i].copy_(t.grad)
        result=step(opt)
        for k in ('exp_avg','exp_avg_sq'):
            for dst,t in zip(snapshots[k],ps,strict=True):
                dst[i].copy_(opt.state[t][k])
        for dst,t in zip(snapshots['param'],ps,strict=True):
            dst[i].copy_(t.detach())
        rows.append(row)
        return result
    try:
        torch.optim.Adam.step=measured
        d=flow_fit.train(model,files,c)
    finally:
        torch.optim.Adam.step=step
    assert len(rows)==d['summary']['steps']==952
    for v,dst in zip([x for k,x in d['model'].items() if k not in ('mu','sd')],snapshots['param'],strict=True):
        assert torch.equal(v,dst[-1])
    out=[]
    for i,row in enumerate(rows):
        out.append({k:checksum(v) for k,v in row.items()})
        for k,vals in snapshots.items():
            out[-1][k]=[checksum(v[i]) for v in vals]
    return d,out


def trace(root,plain=False,control=False):
    assert digest(Path(flow_fit.__file__))=='367fbac2853316486fccba259ab07b0d1cbac3ba238f82baec15de9fc46c7f9b'
    tr=Trial('growtree',74,4000)
    f=tr.folder(root/'target20')
    c=schedule(tr.updates)[0]
    assert c.at==64000
    actual=load(f/'risk-64000.pt')
    origin=parent_risk(root,tr.name,REFERENCE)
    s=actual['summary']
    torch.set_num_threads(s['threads'])
    assert s['threads']==4
    files=samples(f,c.at)
    if plain:
        d,rows=flow_fit.train(origin['model'],files,c),[]
    else:
        d,rows=observe(origin['model'],files,c)
    for k,v in d['summary'].items():
        if k not in ['after','current']:
            assert s[k]==v,k
    h=signature(d['model'])
    base=signature(actual['model'])
    equal=h==base
    info=dict(version=str(torch.__version__),model=h,original=base,matches=equal,
              peak=max(float((v-actual['model'][k]).abs().max()) for k,v in d['model'].items()),
              threads=s['threads'],seed=s['seed'],inputs=[digest(p) for p in files],steps=rows,
              initial=d['summary']['after']['initial']['coverage'],
              uniform=d['summary']['after']['uniform']['coverage'])
    if equal:
        assert s['after']==d['summary']['after']
        if not control:
            return info
    cells=check(root,BANK)['cells']
    new=rescore(d['model'],location(root),REFERENCE)
    p,q=score_table(cells,actual['scores'])
    _,r=score_table(cells,new)
    info.update(tv=float((r-q).abs().sum()/2),max_ratio_change=float((p/q-p/r).abs().max()),draws=[])
    a,b=q.cumsum(0),r.cumsum(0)
    a[-1]=b[-1]=1.
    for seed in SEEDS:
        t=load(f/f'tree-{seed}.pt')['draw_summary']
        assert torch.equal(t['versions'][1],q)
        i,j=t['reset_offset']
        u=t['uniforms'][i:j]
        x=torch.searchsorted(a,u,right=True)
        assert torch.equal(x,t['resets'][i:j,1].long())
        y=torch.searchsorted(b,u,right=True)
        info['draws'].append(dict(seed=seed,count=len(x),different=int((x!=y).sum()),
                                  different_task=int((cells[x]%5!=cells[y]%5).sum())))
        del t,u
    return info


def compare(files):
    docs=[json.loads(p.read_bytes()) for p in files]
    ref=next(x for x in docs if x['matches'])
    for x in docs:
        assert len(x['steps'])==len(ref['steps'])
        if not x['steps']:
            x['first_changes']={}
            continue
        assert list(x['steps'][0])==['batch','logits','ce','loss','grad','exp_avg','exp_avg_sq','param']
        assert len(x['steps'])==len(ref['steps']) and len(x['steps'])==952
        for k in ('version','threads','seed','inputs','original'):
            assert x[k]==ref[k]
        first={}
        for key in ref['steps'][0]:
            for i,(a,b) in enumerate(zip(x['steps'],ref['steps'],strict=True)):
                if a[key]!=b[key]:
                    items=([j for j,(u,v) in enumerate(zip(a[key],b[key],strict=True)) if u!=v]
                           if isinstance(a[key],list) else [])
                    first[key]=[i+1,items]
                    break
        assert 'batch' not in first
        x['first_changes']=first
    for x,file in zip(docs,files,strict=True):
        x.pop('steps')
        x['audit']=digest(file)
    return docs


if __name__=='__main__':
    if sys.argv[1] in ('run','plain','control'):
        d=trace(Path(sys.argv[2]),sys.argv[1]!='run',sys.argv[1]=='control')
    else:
        assert sys.argv[1]=='check'
        d=compare(list(map(Path,sys.argv[2:])))
    print(json.dumps(d,allow_nan=False))
