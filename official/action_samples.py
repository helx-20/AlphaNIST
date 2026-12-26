"""Verify the paired interventions before reducing the individual trials to block counts."""
from hashlib import sha256
from pathlib import Path
import json
import re
import sys
import numpy as np
import torch

BANK='7b956cb0825e03b34334a2fb22e755da6a4b03bc908b2db01a630fb32d00f1b4'
ACTOR='ca3791cc5c99c418b90de1cbdbc31dbf0edd687ebb518340951896cc274bbef0'
TABLE='77f3550d887db248dedce4ec35a218d6d08a689a157bdc20d12f283483628531'
RISK='11bda3b76752cfe7e5bf8379561fbbb49d1d5df26537ecf8f35c8150def8042a'
NETS='e4e53b0c898c6fc6976962874b2e6fa55c5ce35341efdf51b6cb832bb9d62472'
HEAD='963cd61807e8b127db8cb97ae65e4ce056afeaadab942fdc6bb02a918a11b0fd'
MATERIAL='aa8548a75551c1f07271e92321e2cb23d7df32fbbff0955ee920ea97cc5ef679'
SOURCE='93b5aa36efb560f94b4f2ada69fb787663d7bb4bb51c25b9481b7c62f622cabc'
EXTRA='7aac2b3707a44613bd23d738a8acd8afe8ab92182faf0e4a0f0b1f0a9e3ea12f'
MODES=('learned','risk','random','middle')
NAMES=('First','Second','Third','Fourth')
D=(0,1,4,8)
CLOCK=tuple(range(352,416,8))
PANEL='data/target20/search/SearchGrowplainS74U36'
COLUMNS=('n','ab','ac','bc','a_failed','b_failed','c_failed','a_win','b_win','both_fail',
         'a_unsafe','a_timeout','risk_sum')
VALID=('n','xy','xx','yy','same','opposite','tie','absolute','observed_diff','x','y')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path,stamp):
    b=path.read_bytes()
    assert sha256(b).hexdigest()==stamp
    from io import BytesIO
    return torch.load(BytesIO(b),map_location='cpu',weights_only=True)


def law(root,path):
    cells=read(root/'target20/pool62/shared.pt',BANK)['cells']
    scores=read(path,RISK)['scores']
    task=cells%5
    assert len(task)==len(scores)==262144 and scores.dtype==torch.double
    q=.5/len(task)+.5*scores/scores.sum()
    p=.2/torch.bincount(task,minlength=5)[task].double()
    return task,(p/q).float()


def check(header,data,i,rank,mode,cal,task,ratio):
    e=header
    assert (e['index'],e['rank'],e['mode'],e['solver'])==(i,rank,mode,0)
    assert e['seed']==7700000+i*20+rank and e['draws']>=4096
    assert (e['actor'],e['table'],e['risk'],e['nets'],e['head'],e['material'])==(ACTOR,TABLE,RISK,NETS,HEAD,MATERIAL)
    assert all(re.fullmatch('[0-9a-f]{64}',e[k]) for k in ('initial','random','assignment','file'))
    n=e['n']
    steps,end,common=(data[k] for k in ('steps','outcome','shared'))
    assert 0<n<=256 and steps.shape==end.shape==(n,3) and steps.min()>=1
    assert steps.dtype==end.dtype==common.dtype==torch.long
    assert common.shape==(n,2) and end.min()>=0 and end.max()<=2
    assert data['discounted'].shape==(n,3) and data['discounted'].isfinite().all()
    events=data['events']
    assert tuple(z['t'] for z in events)==CLOCK
    selected=set()
    for z in events:
        a,w,r,x=z['ages'],z['width'],z['risk'],z['lanes']
        c=len(w)
        assert x.shape==(c,3) and x.unique().numel()==3*c
        assert c<=min(z['cap'],z['eligible']) and z['cap']==min(32,z['fresh']//2)
        if mode!='learned':
            assert c==min(z['cap'],z['eligible'])
        assert ((a>=8)&(a<=128)).all() and ((r>=0)&(r<=1)).all()
        assert set(w.tolist())<=({8} if cal else set(D))
        if cal:
            assert z['left']==32-z['t']%32
            assert z['boundary'].shape==(c,3) and ((z['boundary']>=0)&(z['boundary']<=1)).all()
        for lane,t in zip(x[:,0].tolist(),a.tolist(),strict=True):
            key=lane,z['t']-t
            assert key not in selected
            selected.add(key)
        slot=z['slot'].long()
        assert ((slot>=0)&(slot<len(task))).all() and torch.equal(task[slot],z['task'])
        assert torch.equal(ratio[slot],z['w'])
        assert z['policy'].shape==(c,150) and z['cloud'].shape==(c,2304)
        assert z['pred'].shape==(c,2,2) and (z['pred']>0).all()
        for field in ('mu','sd','eps','act','policy','cloud','value','w','pred'):
            assert z[field].isfinite().all()
        m,s,noise,action=(z[k] for k in ('mu','sd','eps','act'))
        assert m.shape==s.shape==noise.shape==action.shape==(c,3,8) and (s>0).all()
        for v in (m,s):
            torch.testing.assert_close(v,v[:,:1].expand_as(v),rtol=0.,atol=1.e-5)
        torch.testing.assert_close(action,m+s*noise,rtol=1e-6,atol=1e-6)
        assert torch.equal((noise[:,0]==noise[:,1]).all(1),w==0)
        assert torch.equal((noise[:,1]==noise[:,2]).all(1),w!=0)
    def cat(k):
        return torch.cat([z[k] for z in events])
    idx=cat('lanes')
    assert len(selected)==len(idx)==n and idx.min()>=0 and idx.max()<4096
    assert idx[:,1:].unique().numel()==2*n and not torch.isin(idx[:,0],idx[:,1:]).any()
    width=cat('width')
    assert (steps+cat('ages')[:,None]<=350).all()
    ab=(steps[:,:2].amin(1)-width).clamp_min(0)
    bc=torch.minimum(steps[:,1:].amin(1),width)
    assert torch.equal(common,torch.stack((ab,bc),1))
    if cal:
        remain=torch.cat([torch.full_like(z['width'],z['left']) for z in events])
        return validation(end,steps,remain,cat('boundary'))
    return reduce(end,width,cat('task'),cat('risk'))


def reduce(end,width,task,risk):
    a,b,c=end.T==0
    entries=torch.stack([torch.ones_like(a),a^b,a^c,b^c,~a,~b,~c,a&~b,b&~a,~a&~b,
                         end[:,0]==1,end[:,0]==2,risk.double()],1)
    groups=sum((width==d).long()*j for j,d in enumerate(D))*5+task
    panel=torch.zeros(20,len(COLUMNS),dtype=torch.double)
    return panel.index_add_(0,groups,entries).reshape(4,5,-1).numpy()


def validation(end,steps,remain,boundary):
    y=(end==0).double()
    known=steps<=remain[:,None]
    score=torch.where(known,y,1.-boundary)
    result=[]
    for j in (1,2):
        x=score[:,0]-score[:,j]
        v=y[:,0]-y[:,j]
        product=x*v
        n=known[:,0].long()+known[:,j].long()
        assert torch.equal(x[n==2],v[n==2])
        features=torch.stack([torch.ones_like(x),product,x*x,v*v,product>0,product<0,product==0,
                              x.abs(),v!=0,x,v],1)
        row=torch.zeros(12,len(VALID),dtype=torch.double)
        row.index_add_(0,(remain//8-1)*3+n,features)
        result.append(row.reshape(4,3,-1).numpy())
    return np.stack(result)


def collect(root,jobs,kind):
    cal=kind.startswith('boot')
    trial=kind.endswith('pilot')
    assert kind in ('probe','probe-pilot','boot','boot-pilot')
    paths=[('Boot85Pilotb',31210,2)] if trial and cal else [('Act85v1Pilot',30910,4)] if trial else (
        [('Boot85Formala',31000,96)] if cal else [('Act85v1'+k,30100+96*j,96) for j,k in enumerate(NAMES)])
    parent=jobs/'risk-128000.pt' if cal else root/'target20/search/SearchGrowplainS72U5000/risk-128000.pt'
    task,ratio=law(root,parent)
    pack=[]
    logs={}
    seen={k:set() for k in ('random','assignment','initial','file')}
    for tag,start,count in paths:
        base=jobs/tag
        if cal:
            assert digest(base/'code/action_probe.py')==SOURCE and digest(base/'code/action_boot.py')==EXTRA
        else:
            assert f'{SOURCE}  action_probe.py' in (base/'action.sha').read_text().splitlines()
        folder=base/PANEL
        log=Path(tag+'.log')
        lines=log.read_text()
        assert not re.search(r'Traceback|RuntimeError|AssertionError|SOLVER_FAULT',lines)
        assert lines.count('Training time:')==2 and lines.count('FROZEN_BLOCK')==count*2
        assert lines.count('FROZEN_END')==2 and lines.count(NETS)==4
        if cal and trial:
            assert f'FROZEN_ENDFROZEN_END  01  22  {NETS}{NETS}' in lines
        else:
            assert Path(tag+'.out').read_text().splitlines()[-1]=='DONE'
            for rank in (0,1):
                assert lines.count(f'FROZEN_END {rank} {count} {NETS}')==1
        logs[tag]=digest(log)
        for i in range(start,start+count):
            mode='middle' if cal else MODES[(i-start)%4]
            block=[]
            meta=[]
            for rank in (0,1):
                path=folder/f'block-{i}-{rank}.json'
                entry=json.loads(path.read_bytes())
                for k,pool in seen.items():
                    assert entry[k] not in pool,k
                    pool.add(entry[k])
                data=read(folder/f'fit-{i}-{rank}.pt',entry['file'])
                z=check(entry,data,i,rank,mode,cal,task,ratio)
                failed=int((data['outcome']!=0).sum())
                assert lines.count(f"FROZEN_BLOCK {rank} {i} {mode} {entry['n']} {failed} ")==1
                meta.append([digest(path),entry['file'],entry['n']])
                block.append(z)
            pack.append(dict(index=i,mode=mode,raw=meta,sums=(block[0]+block[1]).tolist()))
    return dict(kind=kind,actor=ACTOR,table=TABLE,risk=RISK,nets=NETS,source=SOURCE,logs=logs,
                fields=VALID if cal else COLUMNS,blocks=pack)


if __name__=='__main__':
    torch.set_num_threads(2)
    summary=collect(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
    print(json.dumps(summary,separators=(',',':'),allow_nan=False))
