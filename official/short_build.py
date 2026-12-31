"""Optional length trial. Bind the same original W, the independent repeat, and both frozen screens."""
from pathlib import Path
from hashlib import sha256
import sys,json
from dense_build import HERE,edit,write
from seven_build import pinned
from pick_long_build import PROOFS,original,ENTRY,RELEASE
from pick_repeat_build import ORACLE,derive as repeat

BASE80='b1646cf7bb4a9818c729067b4ccab0eed4a87a998f870ec09de8dac4b234a095'
LENGTHS={'eighth':8,'single':1,'eighthb':8,'singleb':1}


def label_ok(tag,first):
    return tag in LENGTHS and first==(90 if tag.endswith('b') else 80)

SUPPORT=('short_build.py','short_audit.py','short_rollout.py','test_short_build.py','test_short_rollout.py',
         'pick_repeat_build.py','pick_long_build.py','pick_random_check.py','pick_parent.py','pick_bracket.py',
         'seven_build.py','dense_build.py','piece_select.py','piece_stats.py','matched_signal.py','piece_note.py',
         'PIECE_PLAN_CN.md',*PROOFS)


def first_pair(rev):
    train=original('wpick')
    p={f:(HERE/f).read_bytes() for f in PROOFS if f.startswith('wpick_')}
    assert all(sha256(v).hexdigest()==PROOFS[k] for k,v in p.items())
    edit(p,'wpick_state.py',(ENTRY['wpick'],rev))
    src='wpick_review.py'
    anchor='    return data\n\n\nif __name__=='
    edit(p,src,(anchor,"    from pick_bracket import evidence\n    data['rng_base']=evidence(data,80)\n"+anchor))
    p['pick_bracket.py']=(HERE/'pick_bracket.py').read_bytes()
    edit(p,'pick_bracket.py',('BASES={82:',"BASES={80:'"+BASE80+"',82:"))
    return train,p


def derive(tag,first,rev):
    assert label_ok(tag,first) and len(rev)==40
    unit=LENGTHS[tag]
    train,p=first_pair(rev) if first==80 else repeat('wpick',rev)
    before=dict(train)
    edit(train,'search_trial.py',("family='Wpick'","family='"+tag.capitalize()+"'"))
    edit(train,'commit_guard.py',('from wpick_rollout import Intake','from short_rollout import Intake'))
    for k in ('short_rollout.py','piece_select.py'):
        assert k not in train
        train[k]=(HERE/k).read_bytes()
    p['short_audit.py']=(HERE/'short_audit.py').read_bytes()
    for data,k in [(train,'short_rollout.py'),(p,'short_audit.py')]:
        edit(data,k,("UNIT = 8",f"UNIT = {unit}"))
    if first==90:
        edit(p,'short_audit.py',('[118840,u,rank]','[118840,u+6000,rank]'))
    edit(p,'wpick_state.py',("METHODS={'wpick':'focus'}","METHODS={'"+tag+"':'focus'}"))
    edit(p,'wpick_review.py',("tag=='wpick'","tag=='"+tag+"'"),
         ("data.update(start=entry['actor']","data.update(unit="+str(unit)+",start=entry['actor']"))
    edit(p,'wpick_transfer.py',("'"+('packet86' if first==80 else 'pick86')+"'",f"'short{first}'"))
    key='wpick_replay.py'
    raw=p[key].decode()
    raw=raw[:raw.index('def verify_step(')]+'from short_audit import verify\n\n\n'+raw[raw.index('def physical('):]
    z="        z=weight[np.searchsorted(series['ends'],a//n,side='left'),b]\n"
    assert raw.count(z)==1
    raw=raw.replace(z,'')
    p[key]=raw.encode()
    edit(p,key,("        group,by=verify_step(row,book['method'],rank,j+1,n)",
        z+"        group,by,fixed=verify(row,z,book['method'],rank,j+1,n)\n"+
        "        if (j+1)==1 or (j+1)%100==0:\n            assert all(valid_sha(row[k]) for k in ('proof','used'))"),
         ('        fixed=correct(row,z,n)\n',''),("x['pi'].min()","x['qmin']"),("x['pi'].max()","x['qmax']"))
    assert 'def correct(' not in p[key].decode()
    assert {k for k in before if before[k]!=train[k]}=={'search_trial.py','commit_guard.py'}
    assert set(train)-set(before)=={'piece_select.py','short_rollout.py'}
    assert all(train[k]==original('wpick')[k] for k in ('reach.json','risk_draw.py','weighted_ppo.py','pool_schedule.py','pick_select.py'))
    return train,p


def winner(d,a):
    from piece_note import gates
    return min(gates(d,a),key=lambda m:(d['items'][m+'_W_update_error']['hi'],m),default=None)


def eligible(tag,rev):
    d,a=[json.loads(pinned(f,rev)) for f in ['pieceResults118.json','pieceSignal118.json']]
    h=sha256(pinned('pieceGram118formal.json',rev)).hexdigest()
    assert d['source']==a['gram']==h
    assert {8:'E',1:'S'}[LENGTHS[tag]]==winner(d,a)
    return h


def build(tag,first,rev,op):
    first=int(first)
    assert label_ok(tag,first) and op in ('create','check')
    for k in SUPPORT+('SHORT_TRAIN_CN.md',):
        pinned(k,rev)
    ref=sha256(pinned(f'SearchGrowplainS{first}U4000.json',rev)).hexdigest()
    assert ref==(BASE80 if first==80 else ORACLE)
    h=eligible(tag,rev)
    train,proof=derive(tag,first,rev)
    label=f'short{first}{tag}v1'
    return dict(tag=tag,base=84,first=first,rev=rev,origin=RELEASE,unit=LENGTHS[tag],frozen=h,
                train=write(Path(label),train,op=='create'),audit=write(Path('audit'+label+'r1'),proof,op=='create'))


if __name__=='__main__':
    print(json.dumps(build(*sys.argv[1:]),sort_keys=True,indent=2))
