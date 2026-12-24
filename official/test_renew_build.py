"""Refuse source drift, training budgets other than 36/4000 or accidental changes to PPO."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from renew_build import build,make,RULES,RECEIPT


def main():
    repo=Path(__file__).resolve().parents[1]
    records=[]
    with TemporaryDirectory() as t:
        for rule in RULES:
            dest=Path(t)/rule
            p=build(repo,dest,rule,rule,20,True)
            assert p['anchors']==RECEIPT and p==build(repo,dest,rule,rule,20,False)
            assert p['sha']['renew_plan.py'] not in records
            records.append(p['sha']['renew_plan.py'])
            s=(dest/'commit_guard.py').read_text()
            assert 'cuts+=truncate(' not in s
            assert 'birth=target.draw.mass(slots.long(),cover.root)' in s
            assert s.count('diagnostics.pool.record(ticks,p)')==1
            assert s.index('tickets.record(ticks')<s.index('splitter.copy(p.src')<s.index('cover.copy(p.src')
            subprocess.run([sys.executable,'-B','-c',"""
from search_trial import Trial
from renew_plan import RULE
from more_plan import RECEIPT
from pool_runtime import PoolTarget
from renew_split import RenewalAudit,ReplacementLog
from grow_source import PARENTS
assert RECEIPT['age']==72000 and RECEIPT['source']=='growplain'
assert PARENTS=={'growtree':RECEIPT}
for n in (36,4000):
    t=Trial('growtree',74,n)
    assert t.entropy==.006 and t.arm=='tree' and t.seeds==(74,75)
    assert t.stem=='Renew'+RULE.capitalize()+'S74U'+str(n)
for params in [('growplain',74,36),('growtree',74,5000),('growtree',72,4000)]:
    try:
        Trial(*params)
        raise RuntimeError('bad trial accepted')
    except AssertionError:
        pass
"""],cwd=dest,check=True)
            (dest/'weighted_ppo.py').write_text('pass')
            try:
                build(repo,dest,rule,rule,20,False)
                raise RuntimeError('PPO drift accepted')
            except AssertionError:
                pass
    for bad in ('','unsafe/','unexpected'):
        try:
            make(repo,'tiny',bad,20)
            raise RuntimeError('unregistered score accepted')
        except AssertionError:
            pass
    print('identical GP72 source, fixed actor/optimizer parent, audited selection overlay and negative controls passed')


if __name__=='__main__':
    main()
