"""Check all entropy decisions, loss delegation, identity of the launcher base and optional real parent."""
import copy
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import torch

from span_build import original,build
import span_restore as span


def fails(f,*args):
    try:
        f(*args)
    except AssertionError:
        return
    raise AssertionError('expected rejection')


def schedule(n):
    records=[]
    p={'lr':span.START_LR}
    def update():
        before=p['lr']
        after=before*1.5 if before==span.START_LR else span.START_LR
        records.append((a.entropy_coef,a.learning_rate))
        p['lr']=a.learning_rate=after
        return {'loss':len(records)}
    a=SimpleNamespace(update=update,optimizer=SimpleNamespace(param_groups=[p]),
                      entropy_coef=.006,learning_rate=span.START_LR)
    seen=[]
    def capture(*args):
        seen.append(args)
    prev=span.event
    try:
        span.event=capture
        done=span.schedule(a,n,70)
        fails(done)
        for i in range(n):
            assert a.update()=={'loss':i+1}
        done()
        fails(a.update)
    finally:
        span.event=prev
    boundary={36:24,10000:9000}[n]
    assert [e for e,lr in records]==[.006]*boundary+[0.]*(n-boundary)
    assert len(seen)==n+1 and seen[-1]==('LONG_DONE',70,n)
    for j,(heat,lr) in enumerate(records):
        assert seen[j][:5]==('LONG_STEP',70,j+1,heat,lr)
        assert seen[j][5]==(records[j+1][1] if j+1<n else a.learning_rate)


def test():
    repo=Path(__file__).resolve().parents[1]
    with TemporaryDirectory() as temp:
        p=Path(temp)/'pin'
        assert build(repo,p,True)==build(repo,p,False)
        assert all((p/k).read_bytes()==v for k,v in original(repo).items())
        src=(p/'span_launch.py').read_text()
        assert 'BalancedVariantScore' in src and '59001' in src and '54001' not in src
        assert src.index('complete=schedule(')<src.index('finish=install(')
        subprocess.run([sys.executable,'-c','import span_launch;assert span_launch.SEEDS==(70,71)'],
                       cwd=p,env=dict(os.environ,PYTHONPATH=str(p)),check=True)
    for n in (36,10000):
        schedule(n)
        fails(span.entropy,n,n+1)
        fails(span.entropy,n,0)
    fails(span.entropy,5000,4000)
    x={'state':{1:{'step':torch.tensor(1180020.),'mean':torch.zeros(5)}}}
    y=copy.deepcopy(x)
    span.equal(x,y)
    y['state'][1]['mean'][2]=.0001
    fails(span.equal,x,y)
    if len(sys.argv)==2:
        path=Path(sys.argv[1])
        state=span.source(path)
        for name in ('actor_state_dict','critic_state_dict','optimizer_state_dict'):
            span.equal(state[name],state[name])
        print('official parent verified',state['iter'],span.PARENT[:10])


if __name__=='__main__':
    test()
    print('native update delegation and 9,000 + 1,000 schedule passed')
