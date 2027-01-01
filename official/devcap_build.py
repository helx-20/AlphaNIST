"""Reuse the 112k four-block adaptive restart path and change only the data rule."""
import json,sys,re
from hashlib import sha256
from pathlib import Path

import bend_build
from dense_build import edit,HERE,write
from seven_build import pinned

PLAN='e30a6f6f7ac389105b75445aee76ec4cb28da4ffd70a94502df6af3b753acbea'
RULES={'caplow':'limited','caphigh':'moderate'}


def derive(tag,k,rev):
    assert tag in RULES and type(k) is int and k==112 and re.fullmatch('[0-9a-f]{40}',rev)
    method=RULES[tag]
    parent='bendw'
    a,b=bend_build.derive(parent,k,rev)
    ref,proof=dict(a),dict(b)
    edit(a,'search_trial.py',('self.updates in (36,4000)','self.updates in (36,2000)'),
         ("family='"+parent.capitalize()+"'","family='"+tag.capitalize()+"'"))
    edit(a,'pool_schedule.py',('4000:4000','2000:2000'))
    edit(a,'more_plan.py',('113000,116001','113000,114001'))
    edit(a,'flow_paths.py',('n==4000','n==2000'),('(256000,512000)','(256000,)'))
    edit(a,'flow_hook.py',('self.index==2 and self.draw.at','self.index==len(self.cohorts) and self.draw.at'))
    edit(a,'wpick_rollout.py',('step<=4000','step<=2000'))
    edit(b,'wpick_replay.py',('u<=4000','u<=2000'))
    edit(b,'wpick_state.py',('UPDATES=4000','UPDATES=2000'),('113000,114000,115000,116000','113000,114000'),
         ('[256000,512000]','[256000]'),
         ('METHODS='+repr({parent:bend_build.RULES[parent]}),'METHODS='+repr({tag:method})))
    edit(b,'wpick_review.py',('[256000,512000]','[256000]'),('(36,4000)','(36,2000)'))
    edit(b,'wpick_transfer.py',("'bend116'","'cap114'"))
    edit(b,'pick_bracket.py',('n in (36,4000)','n in (36,2000)'),('if n==4000:','if n==2000:'))
    changes={'search_trial.py','flow_hook.py','flow_paths.py','pool_schedule.py','more_plan.py','wpick_rollout.py'}
    other={'wpick_replay.py','wpick_state.py','wpick_review.py','wpick_transfer.py','pick_bracket.py'}
    if method in ('limited','moderate'):
        assert a['pick_select.py']==(HERE/'pick_select.py').read_bytes()
        cap=.375 if method=='limited' else .5
        changes.add('devcap_cap.py')
        a['devcap_cap.py']=(HERE/'devcap_cap.py').read_bytes()
        changes.add('commit_guard.py')
        edit(a,'commit_guard.py',("dist.get_rank(),'focus',target.folder","dist.get_rank(),'"+method+"',target.folder"))
        bend_build.multiple(a,'wpick_rollout.py',("method=='focus'","method=='"+method+"'",2))
        edit(a,'wpick_rollout.py',
             ('Exactly arm W of pick_select, omitting its two unused control optimizations.',
              'Use the '+method+' rule for the 112k adaptive restart comparison.'),
             ('    pi=proportional(score,lo)',
              '    from devcap_cap import capped\n    pi=capped(score,sq,lo,'+repr(cap)+')'))
        other.add('devcap_audit.py')
        b['devcap_audit.py']=(HERE/'devcap_audit.py').read_bytes()
        lines=b['wpick_replay.py'].decode()
        region=lines[lines.index('    interior='):lines.index('    # Independent implementation:')]
        edit(b,'wpick_replay.py',("method=='focus'","method=='"+method+"'"),
             (region,'    from devcap_audit import certificate\n    certificate(q,score,sq,floor,'+repr(cap)+')\n'))
    assert {f for f in a if ref.get(f)!=a[f]}==changes
    assert {f for f in b if proof.get(f)!=b[f]}==other
    assert a['weighted_ppo.py']==ref['weighted_ppo.py'] and a['clock_state.py']==ref['clock_state.py']
    assert a['reach.json']==ref['reach.json'] and not set(a)&b.keys()
    return a,b


def build(tag,k,rev,op):
    assert op in ('create','check')
    bend_build.eligible(rev)
    assert sha256(pinned('DEVCAP_PLAN_CN.md',rev)).hexdigest()==PLAN
    for f in ('devcap_build.py','devcap_audit.py','test_devcap_build.py','devcap_cap.py','pick_select.py'):
        pinned(f,rev)
    a,b=derive(tag,int(k),rev)
    name=f'cap114{tag}v1'
    return dict(tag=tag,method=RULES[tag],base=112,rev=rev,origin=bend_build.RELEASE,
                control=bend_build.CONTROL,parent=bend_build.PARENT,
                train=write(Path(name),a,op=='create'),audit=write(Path('audit'+name+'r1'),b,op=='create'))


if __name__=='__main__':
    print(json.dumps(build(*sys.argv[1:]),sort_keys=True,indent=2))
