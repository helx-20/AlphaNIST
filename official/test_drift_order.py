"""Independent replay with dictionaries, negative merits, repeated births, ties and few resets."""
import torch
from drift_order import DriftOrder,NAMES,rescore,prices,quote,PRICE,SAME,ACTOR,NETS,LAW,RISK,QUOTE,check_precision
from stream_order import FIRST,REF,ROOM,CHECK,FULL


def run(seed):
    g=torch.Generator().manual_seed(seed)
    order=torch.randperm(FULL,generator=g)
    stream=DriftOrder(order,19123,0,8)
    assert stream.methods==NAMES
    chosen=[set() for _ in range(4)]
    ids=sorted(order[REF+ROOM:].tolist())
    start=torch.zeros(FULL,dtype=torch.long)
    cursor=0
    for i,t in enumerate(CHECK):
        newborn=torch.randperm(FULL,generator=g)
        start[newborn[:[50,0,80,15,300][i%5]]]=t
        start[t-start>=350]=t-1
        a=t-start
        x=torch.randint(-3,5,(FULL,4),generator=g).double()
        if i%7==3:
            x[:,0]=0.
        if i%9==0:
            x[:,1]=-1.
        if i==0:
            x[:]=1.
        e=stream.choose(t,a,x)
        assert len(e.source)==len(set(e.source.tolist()))
        assert not torch.isin(e.source,order[:REF+ROOM]).any()
        if i==0:
            assert e.taken==[0,16,16,16] and len(e.source)==16 and not len(e.destination)
        quota=min(16,int((a[ids]==0).sum())//2)
        assert quota==e.k
        ages=a.tolist()
        vals=x.tolist()
        for j,low in enumerate((32,8,8,8)):
            cand=[s for s in ids if low<=ages[s]<=128 and (s,t-ages[s]) not in chosen[j]]
            assert len(cand)==stream.diag['allowed'][j]
            ranked=sorted(cand,key=lambda z:-vals[z][j])
            use={s for s in ranked[:quota] if vals[s][j]>0}
            assert use==set(e.source[e.membership[:,j]].tolist())
            chosen[j].update((s,t-ages[s]) for s in use)
            assert e.taken[j]==len(use)
        assert torch.equal(e.ages,a[e.source])
        n=len(e.source) if t>=FIRST else 0
        assert torch.equal(e.destination,order[REF+cursor:REF+cursor+n])
        cursor+=n
    assert stream.finish()==cursor<=ROOM


def reject(f):
    try:
        f()
    except AssertionError:
        return
    raise AssertionError('invalid binding accepted')


def check():
    import json,hashlib
    from pathlib import Path
    from tempfile import TemporaryDirectory
    p=torch.tensor([[[2.,1.],[5.,4.]],[[4.,3.],[1.,2.]]],dtype=torch.double)
    w=torch.tensor([.25,1.5])
    h=p[:,:,0]*w.double()[:,None].square()
    d=p[:,:,1]
    base=h-PRICE*d
    assert torch.equal(rescore(p,w,base,rates=SAME),base[:,[0,1,1,1]])
    mean=[30.,1500.,100.]+[0.]*12
    real=[10.,360.,3.]
    pred=[8.,720.]
    q=quote(mean,real,pred)
    assert q==dict(a=.5,b=1.25,rates=[PRICE,PRICE,50.,125.])
    reject(lambda:quote(mean,[1.,float('nan'),1.],pred))
    reject(lambda:quote(mean,real,[2.,0.]))
    r=rescore(p,w,base,rates=tuple(q['rates']))
    assert torch.equal(r[:,:2],base)
    assert torch.equal(r[:,2],h[:,1]-50.*d[:,1])
    assert torch.equal(r[:,3],h[:,1]-125.*d[:,1])
    source=dict(real=real,pred=pred,n=7)
    detail=dict(schedules={k:source for k in NAMES},overlap=[[7]*4 for _ in range(4)],mean=mean)
    obj=dict(policy=ACTOR,nets=NETS,table=LAW,risk=RISK,arms=NAMES,rates=SAME,decision='0'*64,
             records=[dict(index=i,rank=j) for i in range(QUOTE,QUOTE+32) for j in (0,1)],
             mode='price',version='test',count=32,center=dict(sha='pin'),detail=detail,quote=q)
    with TemporaryDirectory() as folder:
        path=Path(folder)/'proof.json'
        def verify():
            path.write_text(json.dumps(obj))
            return prices(path,hashlib.sha256(path.read_bytes()).hexdigest(),'pin','test')
        assert verify()==tuple(q['rates'])
        reject(lambda:prices(path,'1'*64,'pin','test'))
        for key,val in [('policy','wrong'),('center',dict(sha='wrong')),('decision','1'*64),
                        ('records',list(reversed(obj['records']))),('quote',dict(q,b=1.))]:
            old=obj[key]
            obj[key]=val
            reject(verify)
            obj[key]=old
        detail['overlap'][2][3]=6
        reject(verify)
    old=torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision('high')
        check_precision(False)
        reject(lambda:check_precision(True))
        torch.set_float32_matmul_precision('highest')
        reject(lambda:check_precision(False))
    finally:
        torch.set_float32_matmul_precision(old)


if __name__=='__main__':
    torch.set_num_threads(2)
    check()
    for seed in (64,114):
        run(seed)
    print('80k heads, prices, precision, independent eligibility and shared transfer OK')
