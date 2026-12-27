"""Verify the first natural episode of each lane and its policy draws. No simulator import."""
from pathlib import Path
from io import BytesIO
from hashlib import sha256
import sys,os,json,shutil,time
import torch

ACT='ca3791cc5c99c418b90de1cbdbc31dbf0edd687ebb518340951896cc274bbef0'
TABLE='77f3550d887db248dedce4ec35a218d6d08a689a157bdc20d12f283483628531'
RISK='11bda3b76752cfe7e5bf8379561fbbb49d1d5df26537ecf8f35c8150def8042a'
NET='e4e53b0c898c6fc6976962874b2e6fa55c5ce35341efdf51b6cb832bb9d62472'
MATERIAL='aa8548a75551c1f07271e92321e2cb23d7df32fbbff0955ee920ea97cc5ef679'
CATALOG='7b956cb0825e03b34334a2fb22e755da6a4b03bc908b2db01a630fb32d00f1b4'
SOURCE='97afd207c2286de9c0deb06dd4f2ed942d109d019e6728f01de5d331d4b5b6a8'
PLAN='fda50b0f72647357cda22e6bc6587c33ad5d263da7d51c2a12b8fcae8cd9dedb'
PARTS=dict(first=('Sense88v1First',40100,64),second=('Sense88v1Second',40164,64),
           select=('Sense88v1Third',40228,64),hold=('Sense88v1Fourth',40292,64),
           check=('SenseO88Formala',41100,64),pilot=('Sense88v1Pilot',40910,2),
           local=('SenseO88Pilota',41910,2))
TASKS=('large_gear','square16','square12','round8','RJ45')
FIELDS=('policy_150','mean_8','critic','safety','timeout','innovation_8')
REL='data/target20/search/SearchGrowplainS74U36'
CACHE=Path('/dev/shm/TT2-sensitivity88')
WIDTH=4096
LEAVES=('steps','label','slot','task','weight','sd')


def digest(path):
    x=sha256()
    with path.open('rb') as f:
        for s in iter(lambda:f.read(2**20),b''):
            x.update(s)
    return x.hexdigest()


def fingerprint(values):
    h=sha256()
    for x in values:
        h.update(x.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def load(path,stamp):
    data=path.read_bytes()
    assert sha256(data).hexdigest()==stamp
    return torch.load(BytesIO(data),map_location='cpu',weights_only=True)


def law(root,risk):
    cells=load(root/'target20/pool62/shared.pt',CATALOG)['cells']
    score=load(risk,RISK)['scores']
    task=cells%5
    assert len(task)==len(score)==262144
    p=.2/torch.bincount(task)[task].double()
    q=.5/len(score)+.5*score/score.sum()
    assert fingerprint([p,q])==TABLE
    return task,(p/q).float(),q


def audit(z,meta,t,weights):
    assert set(z)==set(LEAVES)|{'data','fields','tasks'} and z['fields']==FIELDS and z['tasks']==TASKS
    assert fingerprint(z[k] for k in LEAVES)==meta['record']
    assert all(z[k].shape==(WIDTH,) for k in LEAVES[:-1]) and z['sd'].shape==(8,)
    assert z['sd'].tolist()==meta['sd'] and (z['sd']>0).all()
    a=z['data']
    n=len(a)
    assert a.shape==(n,169) and a.dtype==torch.float32 and a.isfinite().all()
    s=z['slot'].long()
    assert (s>=0).all() and (s<262144).all()
    assert torch.equal(weights[s],z['weight']) and torch.equal(t[s],z['task'].long())
    length=z['steps'].long()
    y=z['label'].long()
    assert n==length.sum()==meta['rows'] and (length>0).all() and (length<=350).all()
    assert ((y>=0)&(y<=2)).all() and torch.bincount(y,minlength=3).tolist()==meta['totals']
    assert ((y!=2)|(length==350)).all()
    assert (a[:,159:161]>=0).all() and (a[:,159:161].sum(1)<=1.000001).all()
    # The last action-history entry in the next observation is the previous raw policy output.
    # Never compare across a first reset. No command is sent to an actuator.
    valid=torch.ones(n,dtype=torch.bool)
    valid[length.cumsum(0)-1]=False
    action=a[:,150:158]+a[:,161:]*z['sd']
    assert torch.equal(a[1:,142:150][valid[:-1]],action[valid])
    e=a[:,161:].double()
    return dict(rows=n,previous=n-WIDTH,noise=e.sum(0).tolist(),product=(e.T@e).tolist())


def checked(meta,i,r):
    assert meta['index']==i and meta['rank']==r and meta['seed']==7700000+20*i+r
    assert meta['actor']==ACT and meta['table']==TABLE and meta['risk']==RISK
    assert meta['source']==SOURCE and meta['nets']==NET and meta['material']==MATERIAL
    assert meta['solver']==0 and meta['n']==WIDTH and meta['draws']>=WIDTH
    for key in ('file','record','random','initial','assignment'):
        assert len(meta[key])==64 and int(meta[key],16)>=0


def receipt(path,z):
    b=(json.dumps(z,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()
    if path.exists():
        assert path.read_bytes()==b
    else:
        with path.open('xb') as f:
            f.write(b)
    return sha256(b).hexdigest()


def staging(w,src,tag,timeout):
    until=time.monotonic()+timeout
    while not src.is_file() or not src.stat().st_size:
        logs=(w/(tag+'.out')).read_text()
        assert 'STOP ' not in logs and time.monotonic()<until,str(src)
        time.sleep(4)
    for attempt in range(5):
        try:
            return json.loads(src.read_bytes())
        except json.JSONDecodeError:
            if attempt==4:
                raise
            time.sleep(.3)


def folder(root,part):
    return root/PARTS[part][0]/REL


def verified(base,part,i,r,stamp,cache=True):
    assert part in PARTS and r in (0,1) and PARTS[part][1]<=i<PARTS[part][1]+PARTS[part][2]
    name=f'one-{i}-{r}.pt'
    f=CACHE/part/name if cache and (CACHE/part/name).is_file() else folder(base,part)/name
    return load(f,stamp)


def read_index(path,part):
    v=json.loads(path.read_bytes())
    assert v['plan']==PLAN and v['source']==SOURCE and v['part']==part
    assert v['policy']==ACT and v['table']==TABLE and v['risk']==RISK
    tag,start,n=PARTS[part]
    assert v['tag']==tag and len(v['records'])==2*n
    for a,item in enumerate(v['records']):
        assert (item['i'],item['rank'])==(start+a//2,a%2)
    assert v['n']==2*n*WIDTH and v['rows']==sum(y['rows'] for y in v['records'])
    return v


def run(root,risk,base,w,part,dst,cache=False):
    tag,start,count=PARTS[part]
    torch.set_num_threads(4)
    t,weights,_=law(root,risk)
    work=folder(base,part)
    totals=torch.zeros(3,dtype=torch.int64)
    noise=torch.zeros(8,dtype=torch.float64)
    prod=torch.zeros(8,8,dtype=torch.float64)
    records=[]
    sd=None
    if cache:
        CACHE.mkdir(mode=0o700,exist_ok=True)
        assert CACHE.resolve()==CACHE and CACHE.stat().st_uid==os.getuid()
        (CACHE/part).mkdir(mode=0o700,exist_ok=True)
        assert (CACHE/part).resolve()==CACHE/part
    for i in range(start,start+count):
        for rank in (0,1):
            file=work/f'one-{i}-{rank}.pt'
            meta=staging(w,file.with_suffix('.json'),tag,300)
            checked(meta,i,rank)
            b=file.read_bytes()
            assert sha256(b).hexdigest()==meta['file']
            z=torch.load(BytesIO(b),map_location='cpu',weights_only=True)
            if sd is None:
                sd=z['sd'].tolist()
            assert sd==z['sd'].tolist()
            stats=audit(z,meta,t,weights)
            del z
            if cache:
                dest=CACHE/part/file.name
                if dest.exists():
                    assert digest(dest)==meta['file']
                else:
                    assert shutil.disk_usage(CACHE).free>25*2**30+len(b)
                    with dest.open('xb') as f:
                        f.write(b)
            del b
            totals+=torch.tensor(meta['totals'])
            noise+=torch.tensor(stats['noise'],dtype=noise.dtype)
            prod+=torch.tensor(stats['product'],dtype=prod.dtype)
            records.append(dict(i=i,rank=rank,raw=meta['file'],seed=meta['seed'],doc=digest(file.with_suffix('.json')),
                                initial=meta['initial'],random=meta['random'],rows=stats['rows'],verified=stats['previous']))
        if (i+1-start)%8==0:
            print('READ',tag,i+1-start,flush=True)
    for k in ('raw','seed','initial','random','doc'):
        assert len(set(v[k] for v in records))==len(records)
    nrows=sum(v['rows'] for v in records)
    assert nrows-sum(v['verified'] for v in records)==totals.sum()==WIDTH*count*2
    for _ in range(120):
        if (w/(tag+'.out')).read_text().splitlines()[-1]=='DONE':
            break
        time.sleep(2)
    else:
        raise RuntimeError('collection did not complete')
    log=w/(tag+'.log')
    lines=log.read_text().splitlines()
    assert sum(l.startswith('FROZEN_BLOCK ') for l in lines)==2*count
    assert sum(l.startswith('FROZEN_END ') for l in lines)==2
    assert not any(l.startswith(('SOLVER_FAULT','RuntimeError','Traceback')) for l in lines)
    cov=prod/nrows-(noise[:,None]*noise[None,:])/nrows**2
    assert (noise/nrows).abs().max()<.015 and (cov-torch.eye(8)).abs().max()<.025
    result=dict(part=part,tag=tag,records=records,n=int(totals.sum()),rows=nrows,sd=sd,
                totals=totals.tolist(),mean=(noise/nrows).tolist(),covariance=cov.tolist(),
                source=SOURCE,plan=PLAN,policy=ACT,table=TABLE,risk=RISK,catalog=CATALOG,log=digest(log))
    stamp=receipt(dst,result)
    assert read_index(dst,part)==result
    print('READ_OK',part,int(totals.sum()),nrows,stamp,flush=True)


if __name__=='__main__':
    assert len(sys.argv)==7 and sys.argv[6] in ('cache','direct')
    os.umask(0o077)
    run(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]),Path.cwd(),sys.argv[4],Path(sys.argv[5]),sys.argv[6]=='cache')
