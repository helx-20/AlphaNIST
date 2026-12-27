"""Rebuild E and G from the original seal. Preserve valid forecast rows byte for byte."""
import ast
import json
from hashlib import sha256
from pathlib import Path
import sys
from action_build import write
from focus_build import REPO,PLAN,make as original,EXTRA as PREVIOUS
from redo_names import PRIOR,ranking,ARMS
from sprint_gate import decision
from sprint_build import edit
from reach_build import manifest

EXTRA=(*PREVIOUS,'redo_guard.py','redo_names.py','redo_build.py','FOCUS_REDO_CN.md','SearchGrowplainS74U4000.json')
ADDED="""ARMS.update(baseredo=ARMS['focusbase'],meanredo=ARMS['focusmean'])
LINEAR=LINEAR+('meanredo',)
"""
LIVE=sha256((REPO/'official'/'focus_live.py').read_bytes().replace(b'FIELDS=',ADDED.encode()+b'FIELDS=')).hexdigest()


def make(repo,selected,tag):
    old=PRIOR[tag]
    data,source=original(repo,selected,old)
    root=repo/'official'
    assert source['ranking']==ranking(tag) and source['linear']==(tag=='meanredo')
    assert ARMS[tag]==(source['shared'],source['bonus'])==(False,False)
    for k in ['redo_guard.py','redo_names.py']:
        assert k not in data
        data[k]=(root/k).read_bytes()
    ref=(root/'SearchGrowplainS74U4000.json').read_bytes()
    assert sha256(ref).hexdigest()=='b750cbb49f412496fcd491dd120af97731c402bbf1174684f07f3f743676adb7'
    assert 'redo_reference.json' not in data
    data['redo_reference.json']=ref
    edit(data,'renew_plan.py',(f"TAG='{old}'",f"TAG='{tag}'"))
    edit(data,'focus_live.py',('FIELDS=',ADDED+'FIELDS='))
    edit(data,'commit_guard.py',(f"env.device,'{old}')",f"env.device,'{tag}')"),
         ("            event('GROW_BEFORE_UPDATE',int(raw.cfg.seed),random_stamp(torch.device(env.device)))",
          """            stamp=random_stamp(torch.device(env.device))
            event('GROW_BEFORE_UPDATE',int(raw.cfg.seed),stamp)
            if int(raw.cfg.seed) in (74,75):
                from redo_guard import check as check_state
                check_state(int(raw.cfg.seed),32,stamp)"""))
    edit(data,'grow_source.py',("    event('GROW_ACTION',seed,tick,before,after,fingerprint([actions]))",
         """    stamp=fingerprint([actions])
    event('GROW_ACTION',seed,tick,before,after,stamp)
    if seed in (74,75):
        from redo_guard import check
        check(seed,tick,before,after,stamp)"""))
    edit(data,'flow_hook.py',('    outputs=[]','    outputs=[]\n    logits=[]'),
         ("        y=predict(model,part['features']).softmax(1)",
          "        logits.append(predict(model,part['features']))\n        y=logits[-1].softmax(1)"),
         ('    return average(*outputs)',
          '    from redo_guard import corrected\n    return corrected(average(*outputs),logits,outputs)'))
    fresh=manifest(data)
    assert {k for k,h in source['sha'].items() if h!=fresh[k]}=={
        'renew_plan.py','focus_live.py','commit_guard.py','grow_source.py','flow_hook.py'}
    assert set(fresh)-set(source['sha'])=={'redo_guard.py','redo_names.py','redo_reference.json'}
    assert fresh['focus_live.py']==LIVE
    for k,v in data.items():
        if k.endswith('.py'):
            ast.parse(v.decode(),filename=k)
    return data,dict(source,tag=tag,prior=old,live=LIVE,sha=fresh,
                     repair=sha256((root/'FOCUS_REDO_CN.md').read_bytes()).hexdigest())


def name(dest,age):
    tag,=[k for k in PRIOR if dest.name==f'renew{age}{k}v1']
    return tag


def seal(repo,dest,create):
    tag=name(dest,76)
    data,proof=make(repo,decision(repo/'official'),tag)
    write(dest,data,create)
    return proof


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in ('create','check')
    print(json.dumps(seal(REPO,Path(sys.argv[1]),sys.argv[2]=='create'),indent=2))
