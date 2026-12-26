"""Construct both stages against a signed 76k schema and catch mismatched epochs and decisions."""
from hashlib import sha256
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
from pathlib import Path

from renew_build import encode
from opposed_build import make as start
from opposed_parent import TAG,ORIGIN
from sprint_gate import choice,decision
from opposed_recheck import continue_review
from opposed_resume import make
from opposed_review import base,overlay,REPO
from opposed_source import key,parse
from test_sprint_review import reject


def run():
    base_verifier=base(REPO)
    folder=REPO/'official'
    orig=json.loads((folder/'reachgrowplain72.json').read_bytes())
    assert orig['actor']==ORIGIN
    for age in range(73,81):
        k=72 if age<=76 else 76
        assert parse(key(k,'opposed',age))==(k,'opposed',age)
        reject(lambda:parse(f'n{152-k}opposed{age}'))
    for other in ['n76price74','n80price80','n76opposed72','n80opposed81','n80opposed76']:
        reject(lambda:parse(other))
    for src,cap in [('new8',32)]:
        cfg=decision(folder)
        assert all(cfg[k]==v for k,v in choice(src,cap).items())
        reject(lambda:start(REPO,dict(cfg,limit=20)))
        old='a'*40
        new='b'*40
        rec=json.loads((folder/'priceParent76.json').read_bytes())
        rec.update(job=TAG,code=old,age_floor=cfg['age'],fit=cfg['scorer'],limit=cfg['limit'],
                   gate=sha256(encode(cfg)).hexdigest())
        raw=encode(rec)
        v=overlay(base_verifier,cfg,old)
        a,_=start(REPO,cfg)
        b,r=make(REPO,raw,cfg,old)
        q=continue_review(v,new,rec,orig,r)
        assert b['score_origin.json']==a['reach.json'] and b['reach.json']==raw
        for name in ['sprint.json','opposed_noise.py','commit_guard.py','renew_plan.py','renew_split.py','fork_head.py','weighted_ppo.py','fork_returns.py']:
            assert b[name]==a[name]
        assert b"SEEDS=(76,77)" in b['more_plan.py'] and b'SEED+704000+cohort.at' in b['flow_fit.py']
        assert b"PRICE_ORIGIN" in q['more_state.py'] and b"PRICE_ORIGIN" in b['renew_rank.py']
        assert b"RenewOpposedS76U36" in q['renew_check.py']
        assert b"renew80opposed" in q['more_transfer.py']
        for k,val in [('code',new),('gate','c'*64),('fit','d'*64),('age_floor',7),('limit',25),
                      ('seeds',[76,77]),('steps',1520019),('entropy_off',1),('previous','a'*64)]:
            reject(lambda:make(REPO,encode(dict(rec,**{k:val})),cfg,old))
        if src=='new8':
            with TemporaryDirectory() as d:
                tmp=Path(d)
                (tmp/'five_terms').mkdir()
                for f,s in b.items():
                    (tmp/f).write_bytes(s)
                for f,s in q.items():
                    assert f not in b or b[f]==s
                    (tmp/f).write_bytes(s)
                subprocess.run([sys.executable,'-c',"""import sys
sys.path.insert(0,sys.argv[1])
from more_plan import SEEDS
from more_state import TRAIN
from search_trial import Trial
from renew_check import RULE,LIMIT,FIT
assert RULE=='price' and LIMIT==40 and TRAIN=='b'*40 and SEEDS==(76,77)
for u in (36,4000):
    t=Trial('growtree',76,u)
    assert t.stem==f'RenewOpposedS76U{u}' and t.entropy==.006
""",d],check=True)
    print('PAIRED_RESTART_OK')


if __name__=='__main__':
    run()
