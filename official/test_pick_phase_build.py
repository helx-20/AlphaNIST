"""Check that the two crossovers preserve the two original selector streams and restore opposite parents."""
from pick_phase_build import original,derive,PARENTS,RULES,write
import os,sys,subprocess,tempfile
from pathlib import Path
from hashlib import sha256


RUN="""
import sys,torch,numpy as np
from importlib import import_module
from search_trial import Trial
import more_plan as p
import packet_rollout as base
tag=sys.argv[1]
k=int(sys.argv[2])
s,o=k-4,1000*(k-84)
name='packet' if tag=='phasewr' else 'wpick'
parent={'phasewr':'wpick','phaserw':'mixed'}[tag]
state=import_module(name+'_state')
assert state.SEEDS==p.SEEDS==(s,s+1)
assert state.AGES==p.AGES==((k+1)*1000,(k+2)*1000)
for suffix in ('_review','_replay','_transfer'):
    import_module(name+suffix)
assert p.RECEIPT['dataset']==parent and state.PARENTS[tag]==p.RECEIPT
for n in (36,1000,2000):
    age=k*1000+n
    u=36 if n==36 else 2000
    t=Trial('growplain',s,u)
    assert state.ident(tag,age)==(t.stem,u,'control')==(f'{tag.capitalize()}GrowplainS{s}U{u}',u,'control')
    line=f'VERIFIED /dir/model_{age}.pt {128*n} {128*n+15}\\n'.encode()
    assert state.cut(line+b'trail',age)==line
for step in range(1,2001):
    assert base.number(step)==np.random.default_rng([977512,step+o]).integers(4)
    for j in (0,1):
        assert base.local(step,j)==10000000+100*(step+o)+19*j
        if tag=='phaserw':
            from wpick_rollout import selector
            P,v=selector(step,j,16)
            r=np.random.default_rng([118840,step+o,j])
            assert np.array_equal(P,r.permutation(64)) and v==r.random()
assert int(base.indices(np.arange(4096),1).min())==0
print('OK',tag,k,flush=True)
"""


def main():
    for tag in PARENTS:
        t,q=derive(tag,86,'f'*40)
        assert t['reach.json']==original(PARENTS[tag])[0]['reach.json']
        policy=original(RULES[tag])[0]
        for f in ('weighted_ppo.py','packet_rollout.py','commit_guard.py','grow_source.py','pool_schedule.py'):
            assert t[f]==policy[f]
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            write(folder/'train',t,True)
            write(folder/'proof',q,True)
            env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,(folder/'proof',folder/'train',
                     Path.cwd()/'auditreachgrowplain84v1r1'))),CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2')
            subprocess.run([sys.executable,'-c',RUN,tag,'86'],env=env,cwd=tmp,check=True)
    print('both crossover releases, parent, trial, step and 4,000 rollout numbers verified')


if __name__=='__main__':
    main()
