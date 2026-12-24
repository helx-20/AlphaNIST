"""Check all twenty minibatches and the unmodified sampler under soft branch calibration."""
from pathlib import Path
import os
import subprocess
import sys
from tempfile import TemporaryDirectory

from test_finish_build import CODE as CONTROLS,synthetic,rejects
from relax_lock import INTERNAL,TRIALS,source,spec,reference
from relax_build import files,build

MINI="""
from types import SimpleNamespace
from risk_draw import RiskDraw
from relax_loss import adjust

class Recorder:
    def consume(self,failed,weights,drawn,normalized):
        self.weights=weights.clone()
        self.reference=normalized.clone()

rows=32
n=128
coverage=Recorder()
ids=torch.arange(rows*n).reshape(rows,n,1)
storage=SimpleNamespace(training_type='rl',num_transitions_per_env=rows,num_envs=n,device='cpu',
                        observations=ids,actions=ids,values=ids,advantages=ids,returns=ids,actions_log_prob=ids,
                        distribution_params=[ids],Batch=SimpleNamespace)
draw=RiskDraw(storage,4351,coverage=coverage,loss=True)
f=torch.tensor([.25,.5,1.,4/3])
for j in range(2):
    base=torch.rand(rows,n)*1.9+.01
    lineage=f[torch.randint(4,(rows,n))]
    w=base*lineage
    saved=lineage.clone()
    for t in range(rows):
        draw.record(ids[t,:,0]%5,w[t],torch.arange(n)%3==0,lineage[t])
    ref=w.double()
    true=(base*torch.where(lineage<1,lineage.sqrt(),lineage)).double()
    true=(true*true.numel()/true.sum()).float().ravel()
    seen=torch.zeros(rows*n,dtype=torch.long)
    for batch in draw.batches(4,5):
        pos=batch.observations.ravel()
        assert len(pos)==rows*n//4 and torch.equal(batch.loss_weight,true[pos])
        seen.index_add_(0,pos,torch.ones_like(pos))
    assert (seen==5).all() and torch.equal(coverage.weights,w)
    assert torch.equal(draw.relax.views[j],true)
    torch.testing.assert_close(coverage.reference,ref.ravel()/ref.mean(),rtol=1.e-14,atol=1.e-14)
    assert torch.equal(saved,lineage) and draw.relax.consumed==j+1
try:
    adjust(torch.ones(1),torch.tensor([.707]))
except RuntimeError:
    pass
else:
    raise AssertionError('relaxed lineage passed to sampler')
"""
CODE=CONTROLS.replace("name.endswith('c')","name.endswith('d')").replace("'reclose','finishpd'","'reclose','finishpc','finishtc'")+MINI


def test(bankroot='',mode='fixture'):
    assert mode in ('fixture','sealed')
    root=bankroot if mode=='sealed' else ''
    assert mode=='fixture' or root
    repo=Path(__file__).resolve().parents[1]
    for m in TRIALS:
        assert source(m) in ('growplain','growtree') and spec(m,1000)[1]=='tree'
        rejects(spec,reference(m),40)
        rejects(spec,m,5000)
    with TemporaryDirectory() as tmp:
        code=Path(tmp)/'code'
        if root:
            assert build(repo,code,True)==build(repo,code,False)
        else:
            for k,b in files(repo,synthetic()).items():
                f=code/k
                f.parent.mkdir(parents=True,exist_ok=True)
                f.write_bytes(b)
        prefix=f'root={str(root)!r}\nbankroot={str(bankroot)!r}\nkinds={INTERNAL!r}\n'
        result=subprocess.run([sys.executable,'-c',prefix+CODE],cwd=code,env=dict(os.environ,PYTHONPATH=str(code)),
                              stdout=subprocess.PIPE,text=True,check=True)
        assert result.stdout.count('GROW_FIRST ')==12 and result.stdout.count('GROW_SCORE ')==4


if __name__=='__main__':
    test(*sys.argv[1:])
    print('PASS branch-only relaxation and shared six-arm parents')
