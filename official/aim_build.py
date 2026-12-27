"""Use the verified E arm unchanged except for feedback and per-arm tags."""
import ast
import json
from pathlib import Path
from hashlib import sha256
import sys
from focus_build import make as reference,write,REPO,EXTRA as SUPPORT
from aim_live import ARMS,BASE,FIELDS,BUNDLE,ranking,constants
from reach_build import manifest
from sprint_gate import decision
from sprint_build import edit

PLAN='9b9b3394bce67cc656ae21685b76eb7adf971f6346d5bbe85fbebff58be12674'
LIVE='db6f9c9f02df14dfa7e95ebc772a8be4c2c4a10cc1b70b09b2429ae4c4e2e75a'
EXTRA={**SUPPORT,'aim_live.py':LIVE}


def make(repo,selected,tag):
    assert tag in ARMS
    root=repo/'official'
    assert sha256((root/'AIM_TRAIN_CN.md').read_bytes()).hexdigest()==PLAN
    assert sha256((root/'focus_build.py').read_bytes()).hexdigest()=='5ba6c986a402703c35b5db687f82b40c01af89b6a9127e4f266f1a1b71894cbb'
    data,source=reference(repo,selected,'focusbase')
    assert source['age']==8 and source['limit']==40 and source['tag']=='focusbase'
    assert not source['shared'] and not source['linear'] and not source['bonus']
    assert json.loads(data['reach.json'])['actor']==BASE and source['ranking']==ranking(tag)
    for k,h in EXTRA.items():
        if k=='aim_live.py':
            assert k not in data
            data[k]=(root/k).read_bytes()
        assert sha256(data[k]).hexdigest()==h
    edit(data,'action_signal.py',('from focus_live import ARMS','from aim_live import ARMS'))
    edit(data,'renew_plan.py',("TAG='focusbase'",f"TAG='{tag}'"))
    edit(data,'commit_guard.py',("env.device,'focusbase')",f"env.device,'{tag}')"))
    edit(data,'renew_rank.py',('from focus_live import score as priority','from aim_live import score as priority'))
    edit(data,'action_couple.py',('from focus_live import Advice','from aim_live import Advice'),
         ('self.advice.observe(tick,ranker,obs,mu,tx.values.flatten(),age,task,eps)',
          'self.advice.observe(tick,ranker,obs,mu,sd,age,task,eps)'))
    sig=manifest(data)
    assert set(data)==set(source['sha'])|{'aim_live.py'}
    changed={k for k,h in source['sha'].items() if sig[k]!=h}
    assert changed=={'action_signal.py','renew_plan.py','commit_guard.py','renew_rank.py','action_couple.py'}
    for k in changed|{'aim_live.py'}:
        ast.parse(data[k],filename=k)
    ray,g=constants(tag)
    return data,dict(source,tag=tag,plan=PLAN,source_plan=source['plan'],live=LIVE,bundle=BUNDLE,
                     linear=True,origin=BASE,ray=ray,target=g,fields=list(FIELDS),ranking=ranking(tag),
                     signal=sig['action_signal.py'],paired=sig['action_couple.py'],sha=sig)


def name(dest,age):
    tags=[tag for tag in ARMS if dest.name==f'renew{age}{tag}v1']
    assert len(tags)==1,dest
    return tags[0]


def seal(repo,dest,create):
    tag=name(dest,76)
    data,proof=make(repo,decision(repo/'official'),tag)
    write(dest,data,create)
    return proof


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in ('create','check')
    print(json.dumps(seal(REPO,Path(sys.argv[1]),sys.argv[2]=='create'),indent=2))
