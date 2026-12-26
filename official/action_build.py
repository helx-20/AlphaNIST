"""Deterministic build of the four pre-registered policies. No environment or evaluation changes."""
import ast
import json
from hashlib import sha256
from pathlib import Path
import sys
from opposed_build import make as previous
from sprint_build import edit
from sprint_gate import decision
from reach_build import manifest
from action_signal import ARMS,BETA

REPO=Path(__file__).resolve().parents[1]
PLAN='cd66ae4a3495887504486c3efe2a635157505102ffab8550d2c621285e21b26f'
SIGNAL='581adb262c8dfb9bda79d8a57958af9c3d53fb46ae25dfb62ee16e47c3277aaa'
COUPLE='b5b8be1a7ddbdef61687a8ae9c4600d8c8c40ca14862f015fbfb9f3537b81914'


def make(repo,selected,tag):
    shared,bonus=ARMS[tag]
    root=repo/'official'
    assert sha256((root/'ACTION_TRAIN_CN.md').read_bytes()).hexdigest()==PLAN
    data,origin=previous(repo,selected)
    assert origin['tag']=='opposed' and origin['limit']==40 and origin['age']==8
    # "price" is the old runtime switch for the age restriction, frozen encoder
    # and panel schema. Replace the actual selection expression and audit it.
    for name,proof in [('action_couple.py',COUPLE),('action_signal.py',SIGNAL)]:
        assert name not in data
        data[name]=(root/name).read_bytes()
        assert sha256(data[name]).hexdigest()==proof
    del data['opposed_noise.py']
    edit(data,'renew_plan.py',("TAG='opposed'",f"TAG='{tag}'"))
    edit(data,'renew_rank.py',
         ('y=(pred[:,0]*weight.double().square()-89.64052278119091*pred[:,1]).clamp_min(0.)',
          'from action_signal import middle\n    y=middle(p)'))
    edit(data,'commit_guard.py',
         ('from opposed_noise import Coupling','from action_couple import Coupling'),
         ('paired=Coupling(env.num_envs,32*diagnostics.trial.updates,env.device)',
          f"paired=Coupling(env.num_envs,32*diagnostics.trial.updates,env.device,'{tag}')"),
         ('        splitter=Clone(raw)',"""        assert TAG==paired.signal.tag
        original_returns=alg.compute_returns
        @torch.inference_mode()
        def with_contrast(obs):
            original_returns(obs)
            paired.signal.finish(obs,alg.storage,ranker.params['model'])
        alg.compute_returns=with_contrast
        splitter=Clone(raw)"""),
         ("""            success = term.get_term('success')
            if penalty""","""            success = term.get_term('success')
            if not tail:
                paired.signal.end(ticks,done,success & ~fail)
            if penalty"""))
    changed={'renew_plan.py','renew_rank.py','commit_guard.py','action_signal.py','action_couple.py'}
    new=manifest(data)
    assert {k for k,h in new.items() if origin['sha'].get(k)!=h}==changed
    assert set(origin['sha'])-set(new)=={'opposed_noise.py'}
    for name in changed:
        ast.parse(data[name],filename=name)
    return data,dict(origin,tag=tag,plan=PLAN,ranking='1+p*(1-p)',shared=shared,bonus=bonus,
                     beta=BETA,paired=COUPLE,signal=SIGNAL,sha=new)


def write(dest,data,create):
    if create:
        dest.mkdir(exist_ok=False)
        (dest/'five_terms').mkdir()
        for key,content in data.items():
            with (dest/key).open('xb') as f:
                f.write(content)
    found={p.relative_to(dest).as_posix():p.read_bytes() for p in dest.rglob('*')
           if p.is_file() and '__pycache__' not in p.parts}
    assert found==data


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
