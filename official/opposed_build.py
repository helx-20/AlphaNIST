"""Bind the original dynamic policy, threshold-free ranking and the paired sampling change."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys
from sprint_gate import decision
from sprint_build import make as prior,edit
from renew_build import encode
from reach_build import manifest

GATE='1c847d940007ec7b6ff06e7c61cbf540a9545421173c2f3d6062a511bc1d12b5'
NOISE='fa7c88cba946eba6eaaa61038efbb760e7bb551a656f0d541fece0b5713bd5be'
PLAN='28984971b73fbaa6cfa55070c6dfc03d26f6664a85c6993f41427d0245310b25'
PRIOR='840af2b6573d1ebe5349e1547367f4a31a24849265be9d91c7b37a307e3a444b'
GUARD='60a18670199479d37cf80f28731b9121f713b92bb2c676e1b51c3dccb878a13e'


def inject(code,folder):
    assert sha256(code['commit_guard.py']).hexdigest()==GUARD
    assert sha256((folder/'MIRROR_TRAIN_CN.md').read_bytes()).hexdigest()==PLAN
    coupled=(folder/'opposed_noise.py').read_bytes()
    assert sha256(coupled).hexdigest()==NOISE
    assert 'opposed_noise.py' not in code
    result=code.copy()
    result['opposed_noise.py']=coupled
    edit(result,'renew_plan.py',("TAG='sprint'","TAG='opposed'"))
    edit(result,'commit_guard.py',
         ('    unwrapped_act=alg.act',"""    from opposed_noise import Coupling
    paired=Coupling(env.num_envs,32*diagnostics.trial.updates,env.device)
    normal_act=alg.act
    def unwrapped_act(obs):
        return paired.act(ticks,alg,normal_act,obs,cover.root,raw.episode_length_buf)"""),
         ('                    branches+=len(p.dst)',"""                    paired.bind(ticks,p.src,p.dst)
                    branches+=len(p.dst)"""),
         ('        done = out[2].bool()',"""        done = out[2].bool()
        if not tail:
            paired.release(ticks,done)"""),
         ('    def guarded_update():',"""    def guarded_update():
        paired.check_storage(ticks,alg.storage)"""),
         ('        feedback.finish()',"""        feedback.finish()
        paired.save(target.folder,int(raw.cfg.seed),branches)"""))
    assert {k for k,b in result.items() if code.get(k)!=b}=={
        'renew_plan.py','commit_guard.py','opposed_noise.py'}
    for k in ('renew_plan.py','commit_guard.py','opposed_noise.py'):
        compile(result[k],k,'exec')
    return result


def make(repo,selected):
    assert (selected['age'],selected['limit'],selected['source'])==(8,40,'new8')
    assert sha256(encode(selected)).hexdigest()==GATE
    data,proof=prior(repo,selected)
    assert sha256(json.dumps(proof,indent=2).encode()+b'\n').hexdigest()==PRIOR
    new=inject(data,repo/'official')
    return new,dict(proof,tag='opposed',compared=PRIOR,paired=NOISE,plan=PLAN,sha=manifest(new))


def seal(repo,dest,create):
    folder=repo/'official'
    selected=decision(folder)
    assert selected['train'],'The validated setting already has a training trajectory'
    assert (folder/'sprintGate76.json').read_bytes()==encode(selected)
    data,report=make(repo,selected)
    if create:
        dest.mkdir(exist_ok=False)
        (dest/'five_terms').mkdir()
        for k,b in data.items():
            with (dest/k).open('xb') as f:
                f.write(b)
    actual={p.relative_to(dest).as_posix():p.read_bytes() for p in dest.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts}
    assert actual==data
    return report


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[-1] in ('create','check')
    print(json.dumps(seal(Path(__file__).resolve().parents[1],Path(sys.argv[1]),sys.argv[2]=='create'),indent=2))
