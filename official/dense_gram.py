"""Recover diagonal and all delete-one cross sums without exporting policy vectors."""
from pathlib import Path
from hashlib import sha256
import json,re,sys
import numpy as np
import torch

from dense_meter import N,DIM,STEPS,ARMS,OBSERVE,schedule

START='717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa'
NETS='5906283a449a8fc50caaf5ca09cc375e2c3592829543d05c9301b6f9e82c562a'
TABLES=["bdcda13a910266769eba1949924ddc193a27c7e810556fc1c8286315c2697889","f8935513f86d05f99c2f56e9e47fed16028229db7fc5824f0924936c6c937b55","0a27bc6136f3f12bb8d210e9a23fe91888249f16773c45c5966469c6597695d8"]
EARLY='first'
LATE='settled'
NAMES=('sweep','mini')


def digest(path):
    h=sha256()
    with path.open('rb') as src:
        for b in iter(lambda:src.read(1<<20),b''):
            h.update(b)
    return h.hexdigest()


def locate_std(model):
    assert digest(model)==START
    state=torch.load(model,map_location='cpu',weights_only=False)
    actor=state['actor_state_dict']
    params=[(k,v) for k,v in actor.items() if not k.startswith('obs_normalizer.')]
    opt=state['optimizer_state_dict']
    assert state['iter']==84000 and len(opt['param_groups'])==1
    assert all(v.shape==opt['state'][idx]['exp_avg'].shape and v.shape==opt['state'][idx]['exp_avg_sq'].shape
               for (k,v),idx in zip(params,opt['param_groups'][0]['params']))
    keys=[k for k,_ in params]
    assert keys.count('distribution.std_param')==1
    i=keys.index('distribution.std_param')
    assert params[i][1].shape==(8,) and sum(v.numel() for k,v in params)==DIM
    return sum(v.numel() for k,v in params[:i])


def verify(folder,run,i):
    path=folder/f'report-{i}-0.json'
    other=folder/f'report-{i}-1.json'
    reports=[json.loads(f.read_bytes()) for f in (path,other)]
    for s in reports:
        assert s['part']==run and s['actor']==START and s['network']==NETS
        assert set(s['rows'])==set(ARMS)
        assert len({v['first_rng'] for v in s['rows'].values()})==1
        assert len({v['initial'] for v in s['rows'].values()})==3
        assert len({v['material'] for v in s['rows'].values()})==1
    vectors=[]
    for m,table in zip(ARMS,TABLES,strict=True):
        file=folder/f'vector-{i}-{m}.pt'
        assert digest(file)==reports[0]['rows'][m]['file']
        x=torch.load(file,map_location='cpu',weights_only=True)
        assert x.dtype==torch.float32 and x.shape==(2,2,DIM) and torch.isfinite(x).all()
        for r,s in enumerate(reports):
            v=s['rows'][m]
            assert (v['table'],v['index'],v['rank'],v['seed'])==(table,i,r,97000000+20*i+r)
            z=v['count']
            assert len(z)==5 and min(z)==0 and z[0]==0 and z[1]==sum(z[2:])==v['starts']-N
            assert N<=v['starts']<=N*(STEPS+1) and 0<v['slots']<=v['starts']
            assert [b['first'] for b in v['gradients']]==list(OBSERVE)
            for j,b in enumerate(v['gradients']):
                assert 0<=b['gap']<.05 and b['std']>0 and 0<b['mass']<N*32*2.8
                np.testing.assert_allclose(x[j].double().norm(dim=-1).numpy(),b['norm'],rtol=1.e-10,atol=1.e-12)
                if run=='pilot':
                    assert b['relative']<.01 and b['cosine']>.999
                else:
                    assert 'relative' not in b and 'cosine' not in b
        vectors.append(x)
    return dict(files=[digest(path),digest(other)],cards=[s['rows'] for s in reports]),torch.stack(vectors,dim=2)


def project(vectors,offset):
    """vectors[batch,segment,column,arm,parameter]. Each row stores its own diagonal
    and its inner products against all *other* batches summed by arm. A delete-one
    estimate removes both row i and column i, and does not subtract the diagonal twice.
    """
    n,s,k,r,p=vectors.shape
    assert (s,k,r)==(2,2,3) and 0<=offset<=p-8 and n>=2
    total=vectors.sum(dim=0,dtype=torch.double)
    for i in range(n):
        x=vectors[i].double()
        row={}
        for scale in ('full','mean_only'):
            if scale=='mean_only':
                x[...,offset:offset+8]=0.
            d=x@x.transpose(-2,-1)
            other=x@total.transpose(-2,-1)-d
            row[scale]=dict(self=d.tolist(),other=other.tolist())
        yield row


def read(work,folder,model,run):
    tag=folder.name
    assert re.fullmatch('Meter97'+run.title()+'[a-z]',tag)
    assert (work/(tag+'.out')).read_text().splitlines()[-1]=='DONE'
    log=work/(tag+'.log')
    lines=log.read_text().splitlines()
    pts=schedule(run)
    assert [l for l in lines if l.startswith('HOST_RUN ')]==[
        'HOST_RUN '+tag+' 6 7 2b21af59b17d7dd645db68b61eb457d396cfbf9f ca85061c5b88f49a4369e77dfc3857e8aa1e7bdf']
    for text in ('DENSE_BEGIN','DENSE_END'):
        assert sorted(x for x in lines if x.startswith(text+' '))==[
             f'{text} {r} {run} {START} {NETS}' for r in [0,1]]
    assert sorted((int(x.split()[1]),int(x.split()[2])) for x in lines if x.startswith('DENSE_SAMPLE '))==[
               (r,i) for r in [0,1] for i in pts]
    assert len(list(folder.glob('report-*.json')))==2*len(pts)
    assert len(list(folder.glob('vector-*.pt')))==3*len(pts)
    offset=locate_std(model)
    values=torch.empty((len(pts),2,2,3,DIM),dtype=torch.float32)
    rows=[]
    for loc,i in enumerate(pts):
        row,v=verify(folder,run,i)
        rows.append(row)
        values[loc].copy_(v)
    assert len({v['cards'][r]['plain']['first_rng'] for v in rows for r in (0,1)})==2*len(pts)
    for row,summary in zip(rows,project(values,offset),strict=True):
        row.update(summary=summary)
    return dict(run=run,tag=tag,log=digest(log),nets=NETS,actor=START,arms=ARMS,tables=TABLES,
                size=DIM,std_offset=offset,segments=OBSERVE,columns=NAMES,rows=rows)


if __name__=='__main__':
    torch.set_num_threads(3)
    where,folder,model,run,save=sys.argv[1:]
    result=read(Path(where),Path(folder),Path(model),run)
    text=json.dumps(result,allow_nan=False,sort_keys=True,separators=(',',':'))
    with Path(save).open('x') as f:
        f.write(text+'\n')
    print(run,len(result['rows']),result['std_offset'],digest(Path(save)))
