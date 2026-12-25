"""Synthetic decision inputs stay in a temporary directory. They never enter a sealed build."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
import torch

from fixed_build import REPO,pair_code
from fixed_parent import stem,validate
from fixed_draw import CAP,FLOOR,TAGS,FIT,ORIGIN,PLAN,PINS,admitted
from fixed_integrity import cache,events,capacity
from fixed_review import review
from renew_build import encode
from sprint_gate import decision
from sprint_review import overlay,base


def reject(fn):
    try:
        fn()
    except (AssertionError,KeyError):
        return
    raise AssertionError('bad input accepted')


def fixture(name):
    status=dict(ten_paired='pass',ten_direct='unresolved',slot_on_ten='pass',
                slot_on_slot=('pass' if name=='slot' else 'unresolved'),slot_vs_original='pass',
                direct_ten='unresolved',direct_risk='pass',within='pass',current80='pass',uniform80='unresolved')
    return dict(train=True,selected=name,evidence=status,stop=None,law=PINS[name]['law'],
                array=PINS[name]['array'],split_limit=CAP,age_floor=FLOOR,start=ORIGIN,fit=FIT,plan=PLAN)


def logs():
    g=np.random.default_rng(5)
    raw=g.random((2,131072))
    q=np.array([.25,.75])
    counts=[[60000,65536],[121234,131072]]
    after=[512,1152]
    lines=[]; change=[]
    for tick,pos in zip(after,counts,strict=True):
        change.append(dict(at=tick,offsets=pos,tv=0.))
        for j,x in enumerate(pos):
            left=(-x)%65536
            h=sha256(raw[j,x:x+left].tobytes()).hexdigest()
            lines.append(f'FIXED_BUFFER {j} {tick} {x} {left} {h}')
    e=events(lines[::-1],change)
    reject(lambda:events(lines[:-1],change))
    reject(lambda:events(lines+[lines[1]],change))
    reject(lambda:events(lines,[dict(change[0],tv=.1),change[1]]))
    for j,u in enumerate(raw):
        off=[p[j] for p in counts]
        n=off[-1]
        r=dict(total=n,uniforms=torch.from_numpy(u[:n]),remaining_uniforms=torch.from_numpy(u[n:]),
               versions=torch.from_numpy(np.tile(q,(3,1))),after=after,reset_offset=off)
        assert cache(r,j,e,q)==sha256(u.tobytes()).hexdigest()
        r['versions'][1,1]=.6
        reject(lambda:cache(r,j,e,q))
        r['versions'][1,1]=.75
        if j==0:
            r['remaining_uniforms'][0]=0.
            reject(lambda:cache(r,j,e,q))
    b=np.array([[44,3,40,1],[8,16,8,8],[20,0,10,0]])
    assert capacity(b,False)==9
    reject(lambda:capacity(b,True))
    b[:,-1]=0
    assert capacity(b,True)==9
    reject(lambda:capacity(b,False))


SNIPPET="""import sys,os
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import torch,numpy as np
from more_plan import FIXED,SEEDS,PARENTS,RECEIPT,TABLE,RATIO,GATE
from more_state import TRAIN
from search_trial import Trial
from renew_plan import TAG,SHADOW,LIMIT
from renew_split import allocate
from renew_check import describe
from fixed_draw import PINS,prob,certificate
import more_audit
name,tag,leg=sys.argv[2:]
assert certificate(Path(sys.argv[1]),GATE)==FIXED==PINS[name]
assert TABLE==PARENTS['growtree']['table']==FIXED['table']
assert RATIO==PARENTS['growtree']['ratio']==FIXED['ratio']
assert (TABLE==RECEIPT['table'])==(leg=='80')
assert TAG==tag and SHADOW==(tag=='fixedplain') and LIMIT==40
assert SEEDS==((74,75) if leg=='76' else (76,77))
assert TRAIN==('a' if leg=='76' else 'b')*40
for n in (36,4000):
    t=Trial('growtree',SEEDS[0],n)
    assert t.stem==f'Renew{tag.capitalize()}S{SEEDS[0]}U{n}' and t.entropy==.006
task=torch.arange(7)%5
age=torch.tensor([8,0,9,0,7,0,0])
score=torch.tensor([1.,4.,2.,1.,5.,6.,4.],dtype=torch.float64)
g=torch.Generator().manual_seed(27)
p,b=allocate(task,age,torch.ones(7),score,g,40,restricted=True)
assert b==(2,4,2,0 if SHADOW else 2)
assert p.src.tolist()==([] if SHADOW else [2,0])
mock=torch.Generator().manual_seed(27)
torch.randperm(4,generator=mock)
assert torch.equal(mock.get_state(),g.get_state())
z=np.empty(0,dtype=np.int64)
assert describe(z,32,z,z)['mean'] is None
os.environ['NIST_FIXED_TABLE']=str(Path(sys.argv[1])/'fixed.json')
try:prob(FIXED)
except AssertionError:pass
else:raise AssertionError('accepted wrong array')
"""


def run():
    logs()
    sel=decision(REPO/'official')
    rev='a'*40
    init=overlay(base(REPO),sel,rev)
    orig=json.loads((REPO/'official'/'sprintParent76.json').read_bytes())
    for name in ('ten','slot'):
        gate=fixture(name)
        assert admitted(gate)==PINS[name]
        for k,v in [('law','5'*64),('train',False),('fit','0'*64),('plan','a'*64),
                    ('split_limit',32),('age_floor',32),('selected','wrong'),('stop','transfer')]:
            reject(lambda:admitted(dict(gate,**{k:v})))
        reject(lambda:admitted(dict(gate,evidence=dict(gate['evidence'],uniform80='reverse'))))
        arms=[]
        for tag in TAGS:
            a,m=pair_code(REPO,tag,sel,gate)
            arms.append(a)
            rec=dict(orig,tag=tag,code=rev,selected=name,job=stem(tag,4000),gate=m['gate'],
                     copies=int(tag==TAGS[1]),**PINS[name])
            validate(rec)
            for k,v in [('job','RenewSprintS74U4000'),('ratio','a'*64),('fit','e'*64),
                        ('records',rec['records'][:1]*2),('copies',int(tag==TAGS[0]))]:
                reject(lambda:validate(dict(rec,**{k:v})))
            b,n=pair_code(REPO,tag,sel,gate,encode(rec),rev)
            for k in ('fixed_draw.py','fixed.json','pool_catalog.py','flow_draw.py','flow_hook.py',
                      'renew_plan.py','renew_split.py','commit_guard.py','weighted_ppo.py','fork_returns.py'):
                assert a[k]==b[k]
            for end,d,measure,code in [(76,a,m,rev),(80,b,n,'b'*40)]:
                r=review(REPO,init,measure,code,d)
                assert not set(r)&set(d)
                assert ('renew'+str(end)+tag).encode() in r['more_transfer.py']
                with TemporaryDirectory() as tmp:
                    p=Path(tmp)
                    (p/'five_terms').mkdir()
                    for key,val in {**d,**r}.items():
                        (p/key).write_bytes(val)
                    subprocess.run([sys.executable,'-c',SNIPPET,tmp,name,tag,str(end)],check=True)
        assert {k for k,v in arms[0].items() if arms[1][k]!=v}=={'renew_plan.py'}
    print('FIXED_BUILD_OK 2 proposals, 2 arms, 2 legs, random streams, cache boundaries')


if __name__=='__main__':
    run()
