"""Check the generated pin, exact positivity rule and unchanged prior releases."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import subprocess
import sys
from renew_build import build,make


def main():
    repo=Path(__file__).resolve().parents[1]
    for m in ('duration','head'):
        _,proof=make(repo,m,m,20)
        assert proof==json.loads(Path('renew76'+m+'v1.json').read_bytes())
    with TemporaryDirectory() as tmp:
        pin=Path(tmp)/'price'
        proof=build(repo,pin,'price','price',20,True)
        assert proof==build(repo,pin,'price','price',20,False)
        data,ref=make(repo,'price','head',20)
        changed={k for k in ref['sha'] if proof['sha'][k]!=ref['sha'][k]}
        assert changed=={'commit_guard.py','renew_rank.py','renew_split.py','renew_plan.py'}
        subprocess.run([sys.executable,'-c',r"""
import sys,torch
sys.path.insert(0,sys.argv[1])
from renew_split import allocate
from renew_plan import RULE,LIMIT
import renew_rank as r
import fork_head
assert RULE=='price' and LIMIT==20
age=torch.tensor([0]*10+[31,32,33,40,128,129,90,110])
task=age%5
w=torch.ones(len(age))
w[16]=.5
pred=torch.ones(len(age),2,dtype=torch.double)
price=89.64052278119091
pred[:,0]=price
pred[10:,0]+=torch.tensor([9.,2.,0.,2.,1.,5.,8.,-1.])
r.representation=lambda *args:torch.ones((len(age),267),dtype=torch.double)
fork_head.predict_xy=lambda params,f:pred
birth=torch.ones(len(age))
y,_,z=r.score('price',dict(model=None,params=None),None,age,age,age,birth)
assert torch.equal(z,pred)
assert y[10:].tolist()==[9.,2.,0.,2.,1.,5.,8.,0.]
def test(b,expect):
    p,quota=allocate(task,age,w,b,torch.Generator(),20,restricted=True)
    assert p.src.tolist()==expect and not len(set(p.src.tolist())&set(p.dst.tolist()))
    assert quota==(5,10,len(expect),len(expect)) and sum(p.sizes)==5
    assert (age[p.dst]==0).all() and p.dst.unique().numel()==len(p.dst)
test(y,[11,13,14])
test(y*0,[])
birth[14]=2.
b,_,_=r.score('price',dict(model=None,params=None),None,age,age,age,birth)
test(b,[14,11,13])
age[2:10]=31
p,quota=allocate(task,age,w,b,torch.Generator(),20,restricted=True)
assert p.src.tolist()==[14] and quota==(5,2,3,1)
print('price, tie, age, lineage, quota and old pins OK')
""",str(pin)],check=True)


if __name__=='__main__':
    main()
