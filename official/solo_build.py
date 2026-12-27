"""One change beyond the arm labels: never resample a continuing trajectory."""
import ast,json,sys
from hashlib import sha256
from pathlib import Path
from aim_build import make as paired,REPO,write,EXTRA,PLAN as PAIR_PLAN,LIVE
from reach_build import manifest
from sprint_gate import decision
from sprint_build import edit

PLAN='b91b5e07706ca91bb5595f4861ffbfee410b737c2e0470e67f9e167802b0a931'
ARMS={'solozero':'aimzero','solostep':'aimstep'}


def make(repo,selected,tag):
    template=ARMS[tag]
    root=repo/'official'
    assert sha256((root/'AIM_SOLO_CN.md').read_bytes()).hexdigest()==PLAN
    assert sha256((root/'aim_build.py').read_bytes()).hexdigest()=='228801fde0807cf49e10f2d21bd91a681087742178088e5696560a7edfd5ffd1'
    data,item=paired(repo,selected,template)
    assert item['plan']==PAIR_PLAN and item['tag']==template and item['linear'] and not item['bonus']
    assert not item['ray'] and item['target']==int(tag=='solostep')
    assert item['age']==8 and item['limit']==40 and item['live']==LIVE
    edit(data,'aim_live.py',("'aimzero','aimstep','rayzero','raystep'","'solozero','solostep'"))
    edit(data,'renew_plan.py',(f"TAG='{template}'",f"TAG='{tag}'"))
    edit(data,'commit_guard.py',(f"env.device,'{template}')",f"env.device,'{tag}')"))
    edit(data,'renew_split.py',('    n=min(wish,len(renewed)//2)','    n=0  # Score candidates, reserve no copies.'))
    tags={'renew_plan.py','commit_guard.py','aim_live.py','renew_split.py'}
    sig=manifest(data)
    assert set(sig)==set(item['sha']) and {k for k in sig if sig[k]!=item['sha'][k]}==tags
    for k in tags:
        ast.parse(data[k],filename=k)
    return data,dict(item,tag=tag,origin_arm=template,no_split=True,prior_plan=PAIR_PLAN,
                     plan=PLAN,sha=sig,origin_live=LIVE,live=sig['aim_live.py'])


def seal(repo,dest,create):
    tag,=[m for m in ARMS if dest.name==f'renew76{m}v1']
    data,proof=make(repo,decision(repo/'official'),tag)
    write(dest,data,create)
    return proof


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in ('create','check')
    print(json.dumps(seal(REPO,Path(sys.argv[1]),sys.argv[2]=='create'),indent=2))
