"""Continue each 90k policy to 92k. Keep the first three segments and the second seed pair distinct."""
from hashlib import sha256
import json,sys
from pathlib import Path
from dense_build import HERE,edit,write
from seven_build import pinned,shift
from pick_parent import ARMS,connect,phase,ORIGIN
from pick_long_build import MODULES,PROOFS,RELEASE,original,audit,names as previous
from pick_random_check import random_only


PARENTS={'wpick':'719f4e35bc3a3d64a28dc81ca1364a9367380413',
         'mixed':'a6d1639c10546cc25d0b7c8036b78c8dc445ec21'}
CONTROL='f3db26e5cf9bba2e112cdf00dcdf05f58c30169c2c223a53ab5441c33f4def40'
EXTRA=('pick_end_build.py','test_pick_end_build.py','PICK_END_CN.md')
RANDOM=('pick_random_check.py','test_pick_random_check.py','PICK_RANDOM_CN.md')


def names(tag,k,rev=None):
    assert tag in ARMS and type(k) is int and k==90
    return f'pickLong118{tag}90.json',f'pick92{tag}'+('v2' if tag=='mixed' else 'v1')


def schedule(k):
    assert type(k) is int and k==90
    cfg=phase(k)
    assert cfg['offset']==6000 and cfg['first']==86
    return {**cfg,'offset':8000}


def advance(tag,k,rev,entry,upstream):
    data=json.loads(entry)
    cfg=schedule(k)
    assert connect(data,upstream)==phase(k) and data['dataset']==tag and data['code']==PARENTS[tag]
    src=original(tag)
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
    proof=audit(tag,cfg,rev,changes)
    edit(proof,'pick_bracket.py',('BASES={82:',"BASES={86:'"+CONTROL+"',82:"))
    if tag=='mixed':
        src,proof=random_only(src,proof)
    return src,proof


def files(tag,k,rev):
    start,_=names(tag,k)
    old=previous(tag,k-2)[0]
    first=schedule(k)['first']
    entry=pinned(start,rev)
    data=json.loads(entry)
    assert data['code']==PARENTS[tag]
    for f in (*MODULES,*PROOFS,*RANDOM,old):
        assert pinned(f,rev)==pinned(f,PARENTS[tag])
    for f in EXTRA:
        pinned(f,rev)
    control=pinned('SearchGrowplainS86U4000.json',rev)
    assert sha256(control).hexdigest()==CONTROL
    upstream=pinned(old,rev)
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
    return dict(tag=tag,base=k,rev=rev,origin=RELEASE,
                train=write(Path(dest),train,create),audit=write(Path('audit'+dest+'r1'),proof,create))


if __name__=='__main__':
    tag,k,rev,op=sys.argv[1:]
    assert op in ('create','check')
    print(json.dumps(build(tag,int(k),rev,op=='create'),sort_keys=True,indent=2))
