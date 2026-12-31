"""Continue the two force-weighted arms, leaving data selection and PPO byte-identical."""
import ast
from hashlib import sha256
import json,re,subprocess,sys
from pathlib import Path
from dense_build import HERE,edit,write
from contact_late_parent import ARMS,connect,phase,validate,law,BASE,COPIES

RELEASE={
 'bag88boostbackv1':'2481949c640000069d4566bab63ad0ed4d45cb8707dfb8fe2450e7c377cee55e',
 'bag88boostflexv1':'bce60225aa2cefecf211ff6071012a67f75815927e9e16b5f1918eb349d63576',
}


def checked(name,folder):
    raw=Path(name+'.sha').read_bytes()
    assert sha256(raw).hexdigest()==RELEASE[name]
    data={}
    for line in raw.decode().splitlines():
        expected,f=line.split()
        if f.startswith(folder+'/'):
            b=Path(f).read_bytes()
            assert sha256(b).hexdigest()==expected
            data[f[len(folder)+1:]]=b
    assert data
    return data


def original(tag):
    assert tag in ARMS
    base='bag88'+tag+'v1'
    return checked(base,base),checked(base,'audit'+base+'r1')


def names(tag,k):
    assert tag in ARMS and k==88
    return f'contact105{tag}{k}.json',f'seven{k+4}{tag}v1'


def pinned(f,rev):
    assert re.fullmatch('[0-9a-f]{40}',rev)
    data=(HERE/f).read_bytes()
    assert data==subprocess.check_output(['git','-C',str(HERE),'show',rev+':official/'+f])
    return data


def shift(files,keys,mapping):
    """One pass avoids converting a new address a second time. Do not touch content hashes."""
    pattern=r'(?<![0-9a-f])('+'|'.join(str(x) for x in mapping)+r')(?![0-9a-f])'
    for f in keys:
        s=files[f].decode()
        out=re.sub(pattern,lambda x:str(mapping[int(x[0])]),s)
        assert out!=s,f
        ast.parse(out)
        files[f]=out.encode()


def advance(tag,k,rev,entry,upstream):
    src,proof=original(tag)
    data=json.loads(entry)
    cfg=connect(data,upstream)
    assert cfg==phase(k) and data['dataset']==tag
    assert src['reach.json']==upstream
    age,first=cfg['age'],cfg['first']
    before,old_proof=dict(src),dict(proof)
    digest=sha256(entry).hexdigest()
    prev=sha256(src['reach.json']).hexdigest()
    src['reach.json']=entry
    extra={'seven_parent.py','seven_initial.py'}
    src['seven_parent.py']=(HERE/'contact_late_parent.py').read_bytes()
    src['seven_initial.py']=(HERE/'seven_initial.py').read_bytes()
    assert before['restart_initial.py']==(HERE/'restart_initial.py').read_bytes()
    # The old parent was sampled on the unexpanded bank. Both new parents already use boostbag.
    old="""from dense_bag import read_bag
_BAG,_=read_bag()
assert _BAG['actor']==START and _BAG['origin_table']==TABLE
PARENTS={NAME:dict(RECEIPT,table=_BAG['table'],ratio=_BAG['ratio'])}"""
    edit(src,'more_plan.py',(prev,digest),('from reach_parent import','from seven_parent import'),
         ('_cfg=validate(RECEIPT)',f"_cfg=validate(RECEIPT)\nassert RECEIPT['dataset']=='{tag}' and _cfg['age']=={age}"),
         (old,'PARENTS={NAME:dict(RECEIPT)}'),('SEEDS=(80,81)',f'SEEDS=({first},{first+1})'),
         ('range(85000,88001,1000)',f'range({age+1000},{age+4001},1000)'))
    edit(src,'search_trial.py',('84,000',f'{age:,}'),('self.first==80',f'self.first=={first}'))
    edit(src,'grow_source.py',('(78,79)',f'({first-2},{first-1})'),
         ("    p,q=score_table(bank['cells'],risk['scores'])",
          "    from dense_bag import score_table as initial_table\n    p,q=initial_table(bank['cells'],risk['scores'])"))
    for name in ('pool_schedule.py','pool_runtime.py'):
        edit(src,name,('84k state',f'{k}k state'))
    changes={84000:age,84001:age+1,84036:age+36,85000:age+1000,85001:age+1001,
             31000:age-53000,31036:age-53000+36,960000:cfg['offset'],
             1680020:cfg['steps'],16515203072:cfg['count']}
    shift(src,['grow_source.py','pool_schedule.py','flow_fit.py','search_trial.py'],changes)
    edit(proof,'more_state.py',(BASE[tag],rev),('S80U',f'S{first}U'))
    edit(proof,'more_transfer.py',("'bag88"+tag+"'",f"'seven{k+4}{tag}'"))
    edit(proof,'more_audit.py',(prev,digest),
         (sha256(before['flow_fit.py']).hexdigest(),sha256(src['flow_fit.py']).hexdigest()))
    shift(proof,['more_state.py','more_audit.py','more_transfer.py','test_more_state.py'],
          {**changes,80:first,81:first+1})
    assert set(src)-set(before)==extra
    assert {f for f in before if src[f]!=before[f]}=={
        'pool_schedule.py','flow_fit.py','search_trial.py','more_plan.py','pool_runtime.py','grow_source.py','reach.json'}
    assert set(proof)==set(old_proof) and {f for f in proof if proof[f]!=old_proof[f]}=={
        'more_state.py','more_audit.py','more_transfer.py','test_more_state.py'}
    assert ('return_state.py' in src)==('return_index.py' in src)==(tag=='boostback')
    assert ('clock_state.py' in src)==('clock_index.py' in src)==(tag=='boostflex')
    assert sha256(src['starts.json']).hexdigest()==COPIES
    return src,proof


def files(tag,k,rev):
    start,_=names(tag,k)
    for f in ('contact_late_parent.py','contact_late_build.py','dense_build.py','seven_initial.py','restart_initial.py'):
        pinned(f,rev)
    entry=pinned(start,rev)
    assert sha256(entry).hexdigest()=={
        'boostback':'3186bdd66ac2d15f3669b4e4455a2b99e71e27fa07f4f6049a352f64e3e53f8e',
        'boostflex':'eeee69d323a71a01b5898c6a35786145af6f5f5cb0dba2de533ee3d61d6c3646'}[tag]
    data=json.loads(entry)
    validate(data)
    assert sha256(pinned('CONTACT_LATE_CN.md',rev)).hexdigest()=='17631b0d8b622552cb0f90c5b8f4072c9d8c8642db59ccc8a525e5c16d4ef8a8'
    upstream=original(tag)[0]['reach.json']
    prefix=ARMS[tag]+'GrowplainS'+str(phase(k)['first']-2)+'U'
    for n,field in ((36,'pilot'),(4000,'audit')):
        b=pinned(prefix+str(n)+'.json',rev)
        assert sha256(b).hexdigest()==data[field]
        r=json.loads(b)
        assert r['updates']==n and r['code']==data['code'] and not r['solver_faults']
        assert r['parent']==data['previous'] and r['bank']==data['bank']
        assert r['reference']['copies']==COPIES and r['reference']['dataset']=='boostbag'
        assert r['reference'].get('recovery')==tag
        assert (r['entropy_on'],r['entropy_off'])==(n,0) and r['total']['steps']==n*262144
        if n==4000:
            assert r['model']['sha']==data['actor'] and r['lr']==data['lr']
            assert r['refresh'][-1]['sha']==data['risk']
            assert [x['record'] for x in r['ranks']]==data['records']
    return advance(tag,k,rev,entry,upstream)


def build(tag,k,rev,create):
    train,proof=files(tag,k,rev)
    _,dest=names(tag,k)
    return dict(tag=tag,base=k,rev=rev,origin=RELEASE,
                train=write(Path(dest),train,create),audit=write(Path('audit'+dest+'r1'),proof,create))


if __name__=='__main__':
    tag,k,rev,op=sys.argv[1:]
    assert op in ('create','check')
    print(json.dumps(build(tag,int(k),rev,op=='create'),sort_keys=True,indent=2))
