"""Use the actual reset bank. Check both schedules and adverse version, offset and log cases."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from share_replay_build import build
from share_spec import TABLE

CHECKS="""
import numpy as np
from pathlib import Path
import sys
import torch
from share_spec import SHARES,PILOT,TABLE,RATIO
from share_audit import events,verify_laws
from pool_catalog import check,location,score_table,SIZE,WIDTH
from pool_publish import BANK
from state_risk import load
from target_training import fingerprint
import global_audit,flow_proof,global_replay,share_pair,search_trial
from search_trial import Trial
from run_event import event
from contextlib import redirect_stdout
from io import StringIO

def reject(fn,*args):
    try:
        fn(*args)
    except AssertionError:
        return
    raise AssertionError(fn.__name__)

torch.set_num_threads(4)
m,root,verify,training=sys.argv[1:]
for lib in (global_audit,global_replay,flow_proof,share_pair):
    assert Path(lib.__file__).parent==Path(verify)
assert Path(search_trial.__file__).parent==Path(training)
root=Path(root)
trial=Trial(m,PILOT,36)
lines=[]
if m in SHARES:
    import flow_hook
    from pool_catalog import MIXTURE
    buf=StringIO()
    with redirect_stdout(buf):
        for k in trial.seeds:
            event('SHARE_SCHEDULE',k,*MIXTURE)
    lines=buf.getvalue().splitlines()
    reject(events,lines[:-1],m,PILOT)
    reject(events,lines,m,PILOT+2)
    reject(events,lines,next(x for x in SHARES if x!=m),PILOT)
events(lines,m,PILOT)
reject(events,lines+['SHARE_SCHEDULE 202 0.25 0.25 0.25'],m,PILOT)

bank=check(root,BANK)
cells=bank['cells']
tasks=cells.numpy()%5
risk=load(location(root)/'reference.pt')['scores']
r0=torch.ones_like(risk) if m=='flatplain' else risk
p,q=score_table(cells,r0)
assert fingerprint([p,q])==TABLE[m] and fingerprint([(p/q).float()])==RATIO[m]
tables=[q.numpy()]
scores=[]
if m in SHARES:
    scores=[risk.numpy()]
    for v in (1,2):
        rv=risk.roll(19*v)
        scores.append(rv.numpy())
        tables.append(score_table(cells,rv,v)[1].numpy())
elif m=='histplain':
    import catalog_hook
    for v in (1,2):
        tables.append(score_table(cells,risk.roll(v))[1].numpy())
tables=np.stack(tables)
counts=np.array([[4096,1024,2000],[4097,998,1800]],dtype=np.int64)[:,:len(tables)]
result=verify_laws(m,tasks,tables,scores,counts)
assert result['draws']==counts.sum()
if m in SHARES:
    total=np.dot(np.array(SHARES[m]),counts.sum(0))/counts.sum()
    assert result['draw_weighted_share']==total
    reject(verify_laws,m,tasks,tables,[scores[0],scores[2],scores[1]],counts)
    reject(verify_laws,m,tasks,tables[[0,2,1]],scores,counts)
    stale=tables.copy()
    stale[2]=tables[0]
    reject(verify_laws,m,tasks,stale,scores,counts)
    if m=='rampplain':
        reset=tables.copy()
        reset[-1]=score_table(cells,torch.from_numpy(scores[-1]))[1].numpy()
        reject(verify_laws,m,tasks,reset,scores,counts)
bad=counts.copy()
bad[0,-1]=0
reject(verify_laws,m,tasks,tables,scores,bad)
# Replay the actual NumPy CDF logic over three short windows including exact boundary births.
if m in SHARES:
    rng=np.random.default_rng(19847)
    ticks=[0,512,513,1024,1025]
    at=np.concatenate([np.arange(WIDTH if t==0 else 37)+WIDTH*t for t in ticks])
    offsets=np.searchsorted(at//WIDTH,[512,1024],side='right').tolist()
    u=rng.random(len(at))
    slots=[]
    total=np.zeros(5)
    draws=[]
    for r,l,h in zip(tables,[0,*offsets],[*offsets,len(at)],strict=True):
        cdf=r.cumsum()
        cdf[-1]=1.
        x=np.searchsorted(cdf,u[l:h],side='right')
        slots.extend(x)
        cnt=np.bincount(x,minlength=SIZE)
        draws.append(cnt)
        total+=np.bincount(tasks,weights=cnt*p.numpy()/r,minlength=5)
    summary=dict(after=[512,1024],reset_offset=offsets,versions=torch.from_numpy(tables),
                 per_version=torch.from_numpy(np.stack(draws)),weighted_draws=total)
    series=dict(seed=200,seeds=(200,201),offsets=[offsets,offsets],ends=[512,1024],q=list(tables[1:]))
    args=(tasks,p.numpy(),tables[0],at,np.array(slots),u)
    ratio=flow_proof.changes(*args,summary,series)
    assert np.array_equal(ratio,(p.numpy()/tables).astype(np.float32))
    reject(flow_proof.changes,*args,dict(summary,reset_offset=[offsets[0]-1,offsets[1]]),series)
    wrong=np.array(slots)
    wrong[offsets[0]]^=1
    reject(flow_proof.changes,*args[:4],wrong,u,summary,series)
print(m,result['rows'][0]['table'][:8],result['draw_weighted_share'])
"""


def test(root,pins):
    repo=Path(__file__).resolve().parent
    with TemporaryDirectory() as tmp:
        verify=Path(tmp)/'verify'
        first=build(verify,True)
        assert first==build(verify,False)
        for m in TABLE:
            pin=Path(pins)/f'share69{m}v1'
            assert pin.is_dir()
            path=os.pathsep.join(map(str,(verify,pin,repo)))
            subprocess.run([sys.executable,'-c',CHECKS,m,root,str(verify),str(pin)],
                           cwd=tmp,env=dict(os.environ,PYTHONPATH=path),check=True)


if __name__=='__main__':
    test(*sys.argv[1:])
