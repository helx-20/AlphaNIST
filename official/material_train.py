"""Check the two saved material tensors and their committed use at the natural training reset."""
from pathlib import Path
from hashlib import sha256
import json,sys
import torch

BANK='7b956cb0825e03b34334a2fb22e755da6a4b03bc908b2db01a630fb32d00f1b4'
STAMP='aa8548a75551c1f07271e92321e2cb23d7df32fbbff0955ee920ea97cc5ef679'
TAGS={'Stepwise':'stepwise','Backdeep':'backdeep','Search':'plain'}
OTHERS=('Formed','Mixed','Dshuffle','Dbalance','Wpick')


def sha(f):
    return sha256(f.read_bytes()).hexdigest()


def fingerprint(*x):
    h=sha256()
    for t in x:
        h.update(t.contiguous().numpy().tobytes())
    return h.hexdigest()


def summarize(f):
    assert sha(f)==BANK
    data=torch.load(f,map_location='cpu',weights_only=True)
    mats=data['materials']
    assert len(mats)==2
    out=[]
    for i,m in enumerate(mats):
        mu=m['mu']
        geom=m['friction']
        assert mu.shape==(4096,13) and geom.shape==(4096,14,3)
        assert mu.dtype==geom.dtype==torch.float32
        assert (geom[:,0,0]==.5).all()
        assert (mu==geom[:,1:,0]).all()
        assert m['seed']==66+i
        assert m['material']==fingerprint(mu,geom)==STAMP
        out.append(dict(seed=m['seed'],rows=len(mu),stamp=STAMP,
                        model_unique=mu.unique(dim=0).shape[0],solver_unique=geom.unique(dim=0).shape[0],
                        model_start=mu[0].tolist(),geom_start=geom[0,:,0].tolist(),
                        solver_one=fingerprint(geom[0]),solver_full=fingerprint(geom)))
    return out


def pin(checks,pkg):
    paths=list(checks.glob(pkg+'-???????'))
    assert len(paths)==1
    p=paths[0]
    f=p/pkg/'pool_runtime.py'
    z=p/(pkg+'.sha')
    assert z.read_text().splitlines().count(sha(f)+'  '+pkg+'/pool_runtime.py')==1
    src=f.read_text()
    pos=-1
    for text in ("material=self.bank['materials'][dist.get_rank()]","self.material=material['material']",
                 'v.copy_(material[k])','assert fingerprint([self.physical.mu,self.physical.friction])==self.material',
                 'obs,_=env.reset()','assert fingerprint([self.physical.mu,self.physical.friction])==self.material',
                 "event('POOL_START',self.seed,stamp,self.material,"):
        pos=src.index(text,pos+1)
    return dict(version=p.name,source=sha(f),manifest=sha(z))


def verify(root,checks):
    bank=root/'target20'/'pool62'/'shared.pt'
    materials=summarize(bank)
    jobs=[]
    for tag in (*TAGS,*OTHERS):
        for base in (range(80,91,2) if tag in TAGS else [80]):
            updates=4000 if tag in TAGS else 2000
            name=f'{tag}GrowplainS{base}U{updates}'
            path=Path(name+'.log')
            sha0=sha256()
            found={}
            targets={}
            started=set()
            with path.open('rb') as f:
                for j,line in enumerate(f):
                    sha0.update(line)
                    row=line.decode(errors='replace').split()
                    if not row:
                        continue
                    if row[0]=='TARGET_START':
                        assert int(row[2]) not in targets and row[3]==BANK
                        targets[int(row[2])]=j
                    if row[0]=='POOL_START':
                        s=int(row[1])
                        assert s not in found and s in targets and row[3]==STAMP
                        found[s]=j+1
                    if row[0]=='POOL_UPDATE' and row[2]=='1':
                        s=int(row[1])
                        assert s in found
                        started.add(s)
                    if len(started)==2:
                        break
            assert set(found)==started=={base,base+1}
            pkg=None
            if tag in TAGS and base==90:
                pkg='road108'+TAGS[tag]+'v1'
            elif tag in OTHERS:
                pkg='packet86'+tag.lower()+'v1'
            jobs.append(dict(name=name,seeds=sorted(found),lines=found,first_updates_through=j+1,
                             prefix=sha0.hexdigest(),source=pin(checks,pkg) if pkg else None))
    assert len(jobs)==23
    return dict(bank=BANK,stamp=STAMP,records=jobs,materials=materials,
                starts=sum(len(j['seeds']) for j in jobs),source_checks=sum(j['source'] is not None for j in jobs))


if __name__=='__main__':
    torch.set_num_threads(1)
    print(json.dumps(verify(Path(sys.argv[1]),Path(sys.argv[2])),indent=2,allow_nan=False))
