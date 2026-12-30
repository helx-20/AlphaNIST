"""Resume W and R for 2,000 updates twice. Bind parent, selection streams and proof code."""
from hashlib import sha256
import ast,json,sys
from pathlib import Path
from dense_build import HERE,edit,write
from seven_build import pinned,shift
from pick_parent import ARMS,ENTRY,connect,phase,ORIGIN
from pick_bracket import BASES,ordinary

RELEASE={'packet86mixedv1':'332411a2ee37df1190c0692d4067b7617eaa83f4811e595e5b5be4b416accdc8',
         'packet86wpickv1':'90eaf2a1bc842762d928ef2c6a7f1296e53364a14c69532398511b504588a598'}
PROOFS={
    'packet_review.py':'5f08071abec4d982f07a5b60e59e1c4031f16be4bd5b8d229f793447e8de1848',
    'packet_replay.py':'b3441b3c76087cedfaf12d056eb7aefab9ccdd276df82fb180aa3724f88c9a18',
    'packet_transfer.py':'0d09ad1c574aa3216739c7f990491ad62006be6456ea74ff772f437ad0d815af',
    'packet_state.py':'871fb207ca1b915a5cab25c14f01141f09aec04cbc8c6a269badeb5c6ce8bc57',
    'wpick_review.py':'6dadf5db6972c5e2a6249b356edc2a19739ff0d504b707e5ac3b6f4ba029e97e',
    'wpick_replay.py':'0c7b5f7b9ee4c6dfadbaac622c26829621de827658d57e7bbd1da430e7c0df63',
    'wpick_transfer.py':'46a4f6f7abf43bf461944a0d2a82a4dc06cff1ced1c6cb97bc93fd381d3cdf90',
    'wpick_state.py':'fd64ce58251853ec3449a1e3f2e2f932d94d471cd8c92291ef53abb71b2770d1'}
MODULES=('pick_parent.py','pick_bracket.py','pick_long_build.py','PICK_LONG_CN.md','dense_build.py','seven_build.py')


def original(tag):
    assert tag in ARMS
    name=f'packet86{tag}v1'
    raw=Path(name+'.sha').read_bytes()
    assert sha256(raw).hexdigest()==RELEASE[name]
    data={}
    for line in raw.decode().splitlines():
        expected,f=line.split()
        body=Path(f).read_bytes()
        assert sha256(body).hexdigest()==expected
        if f.startswith(name+'/'):
            data[f[len(name)+1:]]=body
    assert Path(name+'.commit').read_text().strip()==ENTRY[tag]
    assert sha256(data['reach.json']).hexdigest()==ORIGIN
    return data


V1='af90ecb7077b2212664df94371d200bd29a2c823'
W1='5345348a26241ffcddbbc243726e28f3d0c7df23'
V1_DIGEST='daf8da3a99244847e5ed499d47c5082ebbdd4aa24794365c58fb8820f44d5433'


def module(name,rev):
    # The running W pilot used v1. Verify the committed builder and rebuild all its outputs byte-for-byte.
    if name=='pick_long_build.py' and rev in (V1,W1):
        import subprocess
        body=subprocess.check_output(['git','-C',str(HERE),'show',rev+':official/'+name])
        assert sha256(body).hexdigest()==V1_DIGEST
        return body
    return pinned(name,rev)


def names(tag,k,rev=None):
    assert tag in ARMS and k in (86,88)
    suffix='v2' if tag=='mixed' and rev!=V1 else 'v1'
    return f'pickLong118{tag}{k}.json',f'pick{k+2}{tag}'+suffix


def audit(tag,cfg,rev,changes):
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
    # Old audits compared two **identical** 84k parents. The two resumed models differ.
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
    shift(audit,[state,transfer,replay,review],{**changes,80:first,81:first+1})
    audit['pick_bracket.py']=(HERE/'pick_bracket.py').read_bytes()
    return audit


def advance(tag,k,rev,entry,upstream):
    data=json.loads(entry)
    cfg=connect(data,upstream)
    assert cfg==phase(k) and data['dataset']==tag and k in (86,88)
    src=original(tag)
    if k==86:
        assert src['reach.json']==upstream
    age,first,offset=cfg['age'],cfg['first'],cfg['offset']
    before=dict(src)
    src['reach.json']=entry
    src['pick_parent.py']=(HERE/'pick_parent.py').read_bytes()
    edit(src,'more_plan.py',(ORIGIN,sha256(entry).hexdigest()),('from reach_parent import','from pick_parent import'),
         ('SEEDS=(80,81)',f'SEEDS=({first},{first+1})'),
         ('range(85000,88001,1000)',f'range({age+1000},{age+2001},1000)'))
    edit(src,'search_trial.py',('84,000',f'{age:,}'),('self.first==80',f'self.first=={first}'))
    edit(src,'grow_source.py',('(78,79)',f'({first-2},{first-1})'),('risk-128000.pt','risk-256000.pt'),
         ("meta['at']==128000","meta['at']==256000"),("[64000,128000]","[256000]"))
    for f in ('pool_schedule.py','pool_runtime.py'):
        edit(src,f,('84k state',f'{k}k state'))
    edit(src,'packet_rollout.py',('[977512,step]',f'[977512,step+{offset}]'),
         ('10000000+100*step+19*rank',f'10000000+100*(step+{offset})+19*rank'))
    if tag=='wpick':
        edit(src,'wpick_rollout.py',('[118840,step,rank]',f'[118840,step+{offset},rank]'))
    changes={84000:age,84001:age+1,84036:age+36,85000:age+1000,86000:age+2000,
             31000:age-53000,31036:age-53000+36,1680020:cfg['steps'],16515203072:cfg['count']}
    shift(src,['grow_source.py','pool_schedule.py','search_trial.py'],changes)
    expected={'pool_schedule.py','search_trial.py','more_plan.py','pool_runtime.py','grow_source.py',
              'reach.json','packet_rollout.py'}
    if tag=='wpick':
        expected.add('wpick_rollout.py')
    assert {f for f in before if before[f]!=src[f]}==expected and set(src)-set(before)=={'pick_parent.py'}
    return src,audit(tag,cfg,rev,changes)


def files(tag,k,rev):
    start,_=names(tag,k)
    for f in (*MODULES,*PROOFS):
        module(f,rev)
    if rev!=V1 and tag=='mixed':
        for f in ('pick_random_check.py','test_pick_random_check.py','PICK_RANDOM_CN.md'):
            pinned(f,rev)
    first=phase(k)['first']
    pinned(f'SearchGrowplainS{first}U4000.json',rev)
    ordinary(HERE,first)
    entry=pinned(start,rev)
    data=json.loads(entry)
    if k==86:
        upstream=original(tag)['reach.json']
    else:
        old=names(tag,k-2)[0]
        upstream=pinned(old,rev)
        assert upstream==pinned(old,data['code'])
        for f in MODULES:
            parent=module(f,data['code'])
            current=module(f,rev)
            if f=='pick_long_build.py' and data['code']==W1:
                assert tag=='wpick' and sha256(parent).hexdigest()==V1_DIGEST
            else:
                assert parent==current
        if tag=='mixed':
            assert data['code']!=V1
            for f in ('pick_random_check.py','test_pick_random_check.py','PICK_RANDOM_CN.md'):
                assert pinned(f,data['code'])==pinned(f,rev)
    connect(data,upstream)
    prefix=f'{ARMS[tag]}GrowplainS{first-2}U'
    for n,field in ((36,'pilot'),(2000,'audit')):
        raw=pinned(prefix+str(n)+'.json',rev)
        assert sha256(raw).hexdigest()==data[field]
        r=json.loads(raw)
        assert r['updates']==n and r['code']==data['code'] and not r['solver_faults']
        assert r['parent']==data['previous']==r['start'] and r['bank']==data['bank'] and r['method']==tag
        assert (r['entropy_on'],r['entropy_off'])==(n,0)
        assert r['total']['steps']==n*1048576 and r['total']['selected']==n*262144
        assert all(r['reference'][f]==json.loads(upstream)[f] for f in ('risk','table','ratio'))
        if n==2000:
            assert r['model']['sha']==data['actor'] and r['lr']==data['lr']
            assert r['refresh'][-1]['sha']==data['risk']
            assert r['prefix']==data['prefix']
            assert [z['hashes'][f"control-{z['seed']}.pt"] for z in r['ranks']]==data['records']
    return advance(tag,k,rev,entry,upstream)


def build(tag,k,rev,create):
    train,proof=files(tag,k,rev)
    _,dest=names(tag,k,rev)
    if tag=='mixed' and rev!=V1:
        from pick_random_check import random_only
        train,proof=random_only(train,proof)
    return dict(tag=tag,base=k,rev=rev,origin=RELEASE,
                train=write(Path(dest),train,create),audit=write(Path('audit'+dest+'r1'),proof,create))


if __name__=='__main__':
    tag,k,rev,op=sys.argv[1:]
    assert op in ('create','check')
    print(json.dumps(build(tag,int(k),rev,op=='create'),sort_keys=True,indent=2))
