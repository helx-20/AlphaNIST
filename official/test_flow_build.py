"""Exercise nonempty random buffers, birth/version boundaries, duplicate paths and the training split."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from flow_build import build


def run():
    repo=Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)/'iso'
        assert build(repo,root,True)==build(repo,root,False)
        subprocess.run([sys.executable,'-c',CHECK],cwd=root,check=True,
                       env=dict(os.environ,PYTHONPATH=str(root),CUDA_VISIBLE_DEVICES=''))


CHECK="""
import torch
from pathlib import Path
from flow_paths import Samples,schedule,check_law,validate,weights,Cohort
from flow_fit import train,signature
from flow_hook import Feedback
from flow_draw import Evolving
from pool_catalog import score_table
from search_trial import Trial
from state_risk import Risk

torch.set_num_threads(1)
for n in (36,5000):
    a,b=Trial('flowplain',66,n),Trial('flowtree',66,n)
    assert b.control==a and a.entropy==b.entropy==.006
    assert a.arm=='control' and b.arm=='tree'
    assert [c.at for c in schedule(n)]==([512,1024] if n==36 else [64000,128000])
rng=torch.Generator().manual_seed(901)
risk=torch.linspace(.0001,.85,262144,dtype=torch.float64)
cells=torch.arange(len(risk))%35
d=Evolving(cells,901,risk)
for j,scores in enumerate((risk,risk.flip(0),risk.square())):
    if j:
        d.tick=j*100
        assert d.change(d.tick,scores)>.1
    p,q=score_table(cells,scores)
    cdf=q.cumsum(0)
    for count in (4096,3,77,201):
        actual=d.draw(count)
        used=d.total
        u=torch.cat(d.tape)[used-count:used]
        assert torch.equal(actual,torch.searchsorted(cdf,u,right=True))
    assert torch.equal(d.tables[j],q)
    assert len(d.tape)==1
assert torch.equal(d.tape[0],torch.rand(65536,dtype=torch.float64,generator=rng))
z=torch.tensor([0,1,2,3,4,5])
birth=torch.tensor([0,100,101,199,200,201])
root=birth*8+z
assert torch.equal(d.mass(z,root,8),d.ratios[[0,0,1,1,1,2],z])

# Two children of the same root go to different lanes. Both have a valid label.
c=Cohort(500,140,12)
x=Samples(8,'cpu',66)
ones=torch.ones(8,dtype=torch.bool)
bad=torch.arange(8)%3==0
old=torch.arange(8)
for t in range(10,150,2):
    roots=t*8+old
    first=torch.randn(8,294,generator=rng)
    x.observe(first,old*0,roots)
    x.copy(torch.tensor([3]),torch.tensor([6]))
    roots[6]=roots[3]
    slot=old.clone()
    slot[6]=slot[3]
    x.observe(first+10,old*0+1,roots,ones.float())
    lin=ones.float()
    lin[[3,6]]=.5
    lin[4]=4/3
    w=d.mass(slot,roots,8)*lin
    x.close(t+2,c,roots,old*0+1,slot,slot%5,w,lin,ones,bad,bad)
x.close(500,c,roots,old*0+1,slot,slot%5,w,lin,~ones,bad,bad)
data=x.collect(c)
keep=validate(data,c,8)
checks=check_law(data,c,cells,d,8)
assert checks['paths']==560 and checks['roots']==490 and checks['held']==48
assert torch.equal(data['x'][3::8],data['x'][6::8])
torch.manual_seed(12)
model=Risk(3).state_dict()
def fit():
    files=[]
    for j in [0,1]:
        path=Path(f'batch-{j}.pt')
        torch.save(dict(data,rank=j,network=signature(model)),path)
        files.append(path)
    return train(model,files,c,8)['summary']['current']
trained=fit()
data['x'][keep]+=11.
assert fit()==trained
data['meta'][0,6]=0
try:
    check_law(data,c,cells,d,8)
except AssertionError:
    pass
else:
    raise AssertionError('accepted invalid ratio')
print('FLOW_OK',checks)
"""

if __name__=='__main__':
    run()
