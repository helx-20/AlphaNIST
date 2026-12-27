"""Preserve H's verified 76k origin and policy. Isolate its second pass on disk."""
import ast
import json
import sys
from hashlib import sha256
from pathlib import Path

from action_build import REPO, write
from focus_resume import make as base
from focus_review import revision
from reach_build import manifest
from sprint_build import edit
from sprint_gate import decision

NAME='renew80riskretryv1'
PREV='renew76riskmeanv1'
PLAN='cde870b1d2ada86046026a57bf0bd3fb07a785b639393c1b84d0256783d0c8dd'
GUARD='bfc9d8da756de252805602d2893daa0370a600a314d4e1f1a4d743c824a92657'
PARENT='722138d8d7a69d71a87262ad5532807a3bf6e9e25b57cfa0e1ef4cda56c9dae9'


def make(repo,content,selected,rev):
    root=repo/'official'
    assert sha256((root/'FOCUS_RETRY_CN.md').read_bytes()).hexdigest()==PLAN
    assert sha256(content).hexdigest()==PARENT
    data,r=base(repo,content,selected,rev)
    assert r['tag']=='riskmean' and r['anchors']==PARENT and r['ranking']=='1+p*(1-p)'
    assert not r['shared'] and not r['bonus']
    assert 'redo_guard.py' not in data
    data['redo_guard.py']=(root/'redo_guard.py').read_bytes()
    assert sha256(data['redo_guard.py']).hexdigest()==GUARD
    edit(data,'flow_hook.py',('    outputs=[]','    outputs=[]\n    logits=[]'),
         ("        y=predict(model,part['features']).softmax(1)",
          "        logits.append(predict(model,part['features']))\n        y=logits[-1].softmax(1)"),
         ('    return average(*outputs)',
          '    from redo_guard import corrected\n    return corrected(average(*outputs),logits,outputs)'))
    edit(data,'search_trial.py',
         ('f"{family}{TAG.capitalize()}S{self.first}U{self.updates}"',
          'f"{family}RiskretryS{self.first}U{self.updates}"'))
    fresh=manifest(data)
    assert set(fresh)-set(r['sha'])=={'redo_guard.py'}
    assert {k for k,v in r['sha'].items() if v!=fresh[k]}=={'flow_hook.py','search_trial.py'}
    for key in ('redo_guard.py','search_trial.py','flow_hook.py'):
        ast.parse(data[key],filename=key)
    return data,dict(r,sha=fresh,physical='riskretry',repair=PLAN)


def seal(repo,dest,create):
    assert dest.name==NAME
    root=repo/'official'
    rev=revision(repo,Path(PREV))
    data,result=make(repo,(root/'riskmeanParent76.json').read_bytes(),decision(root),rev)
    write(dest,data,create)
    return result


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[-1] in ('create','check')
    print(json.dumps(seal(REPO,Path(sys.argv[1]),sys.argv[2]=='create'),indent=2))
