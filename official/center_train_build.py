"""Two fixed prehistories, varying only the candidate inclusion probabilities within each."""
from hashlib import sha256
from pathlib import Path
import sys,json,re
import math
from dense_build import HERE,edit,write
from seven_build import pinned
from pick_phase_build import original,RELEASE

PARENTS={'stickww':'wpick','keepwm':'wpick','stickrw':'mixed','keeprm':'mixed'}
RULES={t:('M' if t.startswith('keep') else 'W') for t in PARENTS}
PLAN='6bbdb6c689f886f1843e13048f2df3cd14b10123a7c1be95e98a254f35548c89'


def gate(d):
    assert d['paired']==96 and d['family']==120 and d['seed']==1188096 and d['boots']==10000
    assert len(d['items'])+len(set(d['missing']))==120
    for stage in ('sweep','mini','update'):
        for k in ('variance','error'):
            name=f'M_R_{stage}_{k}'
            if name not in d['items']:
                assert name in d['missing']
                return False
            item=d['items'][name]
            a,b,c=item['lo'],item['point'],item['hi']
            assert all(map(math.isfinite,(a,b,c))) and a<=b<=c
            if (a>0 if stage=='update' else c>=0):
                return False
    return True


def eligible(rev):
    assert sha256(pinned('CENTER_TRAIN_CN.md',rev)).hexdigest()==PLAN
    for name in ('center_train_build.py','center_train_audit.py','test_center_train.py','center_select.py','pick_select.py',
                 'pick_phase_build.py','center_stats.py','CENTER_PLAN_CN.md','pick_parent.py','seven_build.py','dense_build.py'):
        pinned(name,rev)
    for m in set(PARENTS.values()):
        entry=json.loads(pinned(f'pickLong118{m}86.json',rev))
        for n,key in ((36,'pilot'),(2000,'audit')):
            assert sha256(pinned(m.capitalize()+f'GrowplainS80U{n}.json',rev)).hexdigest()==entry[key]
    gram=sha256(pinned('centerGram118formal.json',rev)).hexdigest()
    report=pinned('centerResults118.json',rev)
    d=json.loads(report)
    assert gram==d['source'] and gate(d)
    return sha256(report).hexdigest()


def derive(tag,k,rev):
    assert tag in RULES and type(k) is int and k==86 and re.fullmatch('[a-f0-9]{40}',rev)
    parent,rule=PARENTS[tag],RULES[tag]
    train,proof,old=original('wpick')
    initial,before=dict(train),dict(proof)
    if parent!='wpick':
        other,_,_=original(parent)
        edit(train,'more_plan.py',(sha256(train['reach.json']).hexdigest(),sha256(other['reach.json']).hexdigest()))
        train['reach.json']=other['reach.json']
    edit(train,'search_trial.py',("family='Wpick'","family='"+tag.capitalize()+"'"))
    edit(proof,'wpick_state.py',(old,rev),("METHODS={'wpick':","METHODS={'"+tag+"':"))
    edit(proof,'wpick_review.py',("tag=='wpick'","tag=='"+tag+"'"))
    edit(proof,'wpick_transfer.py',("'pick88'","'cent88'"))
    if rule=='M':
        assert train['pick_select.py']==(HERE/'pick_select.py').read_bytes()
        train['center_select.py']=(HERE/'center_select.py').read_bytes()
        proof['center_train_audit.py']=(HERE/'center_train_audit.py').read_bytes()
        edit(train,'wpick_rollout.py',('    pi=proportional(score,lo)',
             "    from center_select import probabilities\n    pi=probabilities(aux[:,:3],mx)[0]['M']"),
             ('Exactly arm W of pick_select, omitting its two unused control optimizations.',
              'Arm M preserves the expected pre-normalization advantage mean.'))
        content=proof['wpick_replay.py'].decode()
        old_test=content[content.index('    interior='):content.index('    # Independent implementation:')]
        edit(proof,'wpick_replay.py',(old_test,'    from center_train_audit import confirm\n    confirm(q,s,score,floor)\n'))
    changed={'search_trial.py'}|({'more_plan.py','reach.json'} if parent!='wpick' else set())
    altered={'wpick_state.py','wpick_review.py','wpick_transfer.py'}
    if rule=='M':
        changed|={'wpick_rollout.py','center_select.py'}
        altered|={'wpick_replay.py','center_train_audit.py'}
    assert {n for n in train if initial.get(n)!=train[n]}==changed
    assert {n for n in proof if before.get(n)!=proof[n]}==altered
    return train,proof


def build(tag,k,rev,op):
    assert tag in RULES and int(k)==86 and op in ('create','check')
    frozen=eligible(rev)
    train,proof=derive(tag,int(k),rev)
    name=f'pick88{tag}v1'
    return dict(tag=tag,base=86,rev=rev,origin=RELEASE,frozen=frozen,parent=PARENTS[tag],second=RULES[tag],
                train=write(Path(name),train,op=='create'),audit=write(Path('audit'+name+'r1'),proof,op=='create'))


if __name__=='__main__':
    print(json.dumps(build(*sys.argv[1:]),sort_keys=True,indent=2))
