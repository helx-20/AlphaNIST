"""Small independent validation of four-way collection and held-out selection."""
import torch
from pathlib import Path
from tempfile import TemporaryDirectory
from teach_fit import fit,Risk,read,split,signature

torch.manual_seed(14601)
torch.set_num_threads(1)
with TemporaryDirectory() as top:
    p=Path(top)
    old=p/'old.pt';torch.save(dict(model=Risk().state_dict()),old)
    current=[]
    for j in range(4):
        ids=torch.randperm(100)
        y=torch.randint(0,3,(100,))
        m=torch.stack((ids,torch.ones_like(ids)*350,ids,y,(y==1).long(),ids%5),1).int()
        d=dict(actor='test',screen='n',bank='b',collector='a',engine='x',repeat=4,rank=j,seed=j,steps=350,
               x=torch.randn(100,2,294),meta=m)
        dest=p/(str(j)+'.pt')
        torch.save(d,dest);current.append(dest)
    x,m,_=read(current)
    ids=split(m,100)
    assert sum(len(k) for k in ids.values())==400
    a,b,c=[set(m[i,0].tolist()) for i in ids.values()]
    assert not a&b and not b&c and not a&c and len(a|b|c)==100
    r=fit(old,current,epochs=3,expected=100)
    t=r['summary']
    assert 1<=t['best_epoch']<=3 and t['current']==signature(r['model']) and t['current']!=t['previous']
    for bad in (current[:-1],list(reversed(current)),[current[0]]*4):
        try:fit(old,bad,epochs=2,expected=100)
        except ValueError:pass
        else:raise AssertionError('shards')
print('TEACH_CPU_OK')
