"""Wire a locked, frozen two-policy gate into the exact existing 15-second evaluator."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

import torch

from five_banks import EVAL,OFFICIAL
from route_policy import Router,MODES
from route_tables import VALID,DEV,TEST,table,classifier,policies
from state_risk import digest

PARTITION='97d2dcc5cec76c7c94f9fd2bdb8788c3b8e79c9918fa46c07630c95ebde073f1'


def key_for(level):
    return hashlib.sha256(float(level).hex().encode()).hexdigest()[:12]


def directory(root,name,mode,level,seed):
    assert re.fullmatch(r'[a-z][a-z0-9]+',name) and mode in MODES
    assert math.isfinite(level) and -1<=level<=1 and seed in (*VALID,*TEST)
    return root/'route64'/name/mode/key_for(level)/str(seed)


def authorize(root,name,mode,level,seed,proof):
    assert type(level)==float and (level in (-1.,1.) or 0.<=level<1.)
    assert mode in MODES and proof['key']==name and proof['old']==OFFICIAL
    tables=Path('routeTables64.json')
    assert digest(tables)==PARTITION
    if seed in VALID:
        assert seed not in TEST
        if level==1.:
            assert mode=='step' and name=='poolplain55'
        elif name=='poolplain55' and level==.05:
            assert seed==DEV[0]
        elif level==-1.:
            assert mode=='step' and (name.endswith('59') or name=='poolplain55')
        else:
            plan=Path('routeGrid64.json')
            assert name.endswith('59') and digest(plan)==os.environ['GRID64']
            grid=json.loads(plan.read_bytes())
            assert grid['tables']==PARTITION
            if mode=='step':
                assert level in grid['levels']
            else:
                bound=Path(f'routeStart64-{name}.json')
                assert digest(bound)==os.environ['START64']
                data=json.loads(bound.read_bytes())
                assert data['proof']==proof and data['tables']==PARTITION and data['level']==level
        return 'validation'
    assert seed in TEST and name.endswith('59') and 0<=level<1.
    lock=Path(f'routeLock64-{name}.json')
    assert digest(lock)==os.environ['LOCK64']
    data=json.loads(lock.read_bytes())
    assert data['tables']==PARTITION and data['proof']==proof
    assert data['interior'][mode]['level']==level and tuple(data['validation'])==tuple(VALID)
    return 'test'


def setup(root,name,mode,level,seed):
    bank=table(root,seed)
    a,b,proof=policies(root,name)
    kind=authorize(root,name,mode,level,seed,proof)
    risk=classifier(root)
    out=directory(root,name,mode,level,seed)
    assert not out.exists()
    spec=dict(**proof,mode=mode,level=level,bank=digest(bank),seed=seed,kind=kind,
              risk=digest(risk),source=EVAL,split=PARTITION,
              runtime=digest(Path(__file__)),policy=digest(Path(__file__).with_name('route_policy.py')))
    for k in ('GRID64','START64','LOCK64'):
        if os.getenv(k):
            assert re.fullmatch('[a-f0-9]{64}',os.environ[k])
            spec[k]=os.environ[k]
    return a,b,bank,risk,out,spec


def build(src):
    assert digest(src)==EVAL
    source=src.read_text()
    edits=[
        ('    actor.eval()', '    actor.eval()\n'
         '    assert env.clip_actions is None and int(env.max_episode_length)==375\n'
         '    global router\n'
         "    router=Router(actor,alternate,risk_file,spec['level'],spec['mode'],env.device,n)"),
        ('        a = actor(obs, stochastic_output=True)', '        a = router.forward(t,obs)'),
        ("    d['raw_over_09_10'] =", "    d['gate']=router.save(output.parent/f'gate-{seed}.pt',keep,length)\n"
         "    d['raw_over_09_10'] ="),
        ('        json.dump(result,f,allow_nan=False)', '        json.dump(dict(**result,routing=spec),f,allow_nan=False)')]
    for old,new in edits:
        assert source.count(old)==1
        source=source.replace(old,new)
    return compile(source,str(src)+'[route]','exec')


def prepare(root,name,mode,level,seed):
    model,other,bank,risk,out,description=setup(root,name,mode,float(level),int(seed))
    assert not any(os.getenv(k) for k in ('CAPTURE_DIR','RESET_TRIAL','REPEAT_SOURCE','NIST_ACTION_TAIL','NIST_VALUE_AUDIT'))
    assert torch.cuda.device_count()==1 and torch.cuda.current_device()==0
    assert torch.cuda.get_device_name(0) in ('NVIDIA GeForce RTX 4090','NVIDIA GeForce RTX 4090 D')
    os.environ.update(MODEL=str(model),MIXED_BANK=str(bank),BANK_SHA256=description['bank'],
                      FIVE_QUICK='1',FIVE_SECONDS='15',LANES='2560',NIST_CAP='0.9',NIST_REWARD='five',
                      EVAL_SEED=str(seed),NIST_EVAL_COOL='1',NIST_EVAL_MARGIN='1',RESULT=str(out/'trials.json'))
    out.mkdir(parents=True,exist_ok=False)
    print('ROUTE_START',name,mode,description['level'],description['kind'],seed,description['new'],flush=True)
    return other,risk,description


if __name__=='__main__':
    assert len(sys.argv)==6
    alternate,risk_file,spec=prepare(Path(sys.argv[1]),*sys.argv[2:])
    sys.argv=sys.argv[:1]
    exec(build(Path(__file__).with_name('evaluate.py')),globals())
