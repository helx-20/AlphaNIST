"""Replicate 84k W and R from the original common checkpoint with a new training and selection stream."""
from hashlib import sha256
from pathlib import Path
import sys,json
from dense_build import HERE,edit,write
from seven_build import shift,pinned
from pick_long_build import original,PROOFS,ENTRY,RELEASE
from pick_random_check import random_only

ORACLE='2f18406cb8463e6089c6d836ff69e8914f7d89207e9fdcee9721f1f4a8e05bef'
SEED=90
OFFSET=6000

def audit(tag,cfg,rev):
    head='wpick' if tag=='wpick' else 'packet'
    first=cfg['first']
    audit={f:(HERE/f).read_bytes() for f in PROOFS if f.startswith(head+'_')}
    assert all(sha256(b).hexdigest()==PROOFS[f] for f,b in audit.items())
    state,transfer,replay,review=[head+'_'+k+'.py' for k in ('state','transfer','replay','review')]
    edit(audit,state,(ENTRY[tag],rev),('S80U',f'S{first}U'))
    gate="    assert sorted(rows('PACKET_STREAM_OK'))==[f'PACKET_STREAM_OK {s} 32' for s in SEEDS]"
    if tag=='mixed':
        anchor="    header,=rows('HOST_RUN')"
        edit(audit,state,(anchor,gate+'\n'+anchor),("{'formed':'balance','mixed':'shuffle'}","{'mixed':'shuffle'}"))
    else:
        edit(audit,replay,('[118840,u,rank]',f"[118840,u+{cfg['offset']},rank]"))
    assert audit[state].decode().count(gate)==1
    edit(audit,transfer,("'packet86'",f"'pick{cfg['age']//1000+2}'"))
    base=audit[review].decode()
    # Compare these two arms directly at the end. The archived RNG reference uses another parent.
    end="    base=Path('SearchGrowplainS80U4000.json')" if tag=='wpick' else '    return data\n\n\ndef compare('
    assert base.count(end)==1
    body=base.split(end)[0]+f"""    from pick_bracket import evidence
    data['rng_base']=evidence(data,{first})
    return data


if __name__=='__main__':
    root,tag,n=sys.argv[1:]
    assert tag=='{tag}' and int(n) in (36,2000)
    torch.set_num_threads(4)
    print(json.dumps(run(Path(root),tag,int(n)),allow_nan=False,indent=2,sort_keys=True))
"""
    audit[review]=body.encode()
    shift(audit,[state,replay,review],{80:first,81:first+1})
    audit['pick_bracket.py']=(HERE/'pick_bracket.py').read_bytes()
    edit(audit,'pick_bracket.py',("BASES={82:", "BASES={90:'"+ORACLE+"',82:"))
    return audit



def derive(tag,rev):
    assert tag in ('wpick','mixed') and len(rev)==40
    t=original(tag)
    before=dict(t)
    edit(t,'search_trial.py',('self.first==80','self.first==90'))
    edit(t,'more_plan.py',('SEEDS=(80,81)','SEEDS=(90,91)'))
    edit(t,'packet_rollout.py',('[977512,step]',f'[977512,step+{OFFSET}]'),
         ('10000000+100*step+19*rank',f'10000000+100*(step+{OFFSET})+19*rank'))
    proof=audit(tag,dict(age=84000,offset=OFFSET,first=SEED),rev)
    changed={'more_plan.py','search_trial.py','packet_rollout.py'}
    if tag=='mixed':
        t,proof=random_only(t,proof)
    else:
        edit(t,'wpick_rollout.py',('[118840,step,rank]',f'[118840,step+{OFFSET},rank]'))
        changed.add('wpick_rollout.py')
    assert t.keys()==before.keys() and {k for k in t if t[k]!=before[k]}==changed
    assert all(t[k]==original('mixed')[k] for k in ('reach.json','risk_draw.py','weighted_ppo.py','pool_schedule.py'))
    return t,proof


def build(tag,k,rev,op):
    assert k=='84' and op in ('create','check')
    for f in ('pick_repeat_build.py','test_pick_repeat_build.py','PICK_REPEAT_CN.md','pick_long_build.py',
              'pick_bracket.py','pick_parent.py','pick_random_check.py','seven_build.py','dense_build.py',*PROOFS):
        pinned(f,rev)
    assert sha256(pinned('SearchGrowplainS90U4000.json',rev)).hexdigest()==ORACLE
    t,p=derive(tag,rev)
    dest='pick86'+tag+('v1' if tag=='wpick' else 'v2')
    return dict(tag=tag,base=84,rev=rev,origin=RELEASE,
                train=write(Path(dest),t,op=='create'),audit=write(Path('audit'+dest+'r1'),p,op=='create'))


if __name__=='__main__':
    print(json.dumps(build(*sys.argv[1:]),sort_keys=True,indent=2))
