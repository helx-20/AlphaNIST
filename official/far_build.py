"""Continue the two force-weighted data arms, leaving data selection and PPO byte-identical."""
import ast
from hashlib import sha256
import json,re,subprocess,sys
from pathlib import Path
from dense_build import HERE,edit,write
from far_parent import ARMS,connect,phase,validate,law,BASE,COPIES

RELEASE={
    "twin92forcefreshv1": "0e01819f267af88e282c3c27a5de51e37bad73659b6065502d7d0c34a112fe6c",
    "twin92forcestayv1": "73d5580a20a3ec3dfe9c3397a70fb3d0c91225215c96c7410623ba81e70780d7"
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
    base='twin92'+tag+'v1'
    return checked(base,base),checked(base,'audit'+base+'r1')


def names(tag,k):
    assert tag in ARMS and k in (92,96)
    return f'farForce105{tag}{k}.json',f'far{k+4}{tag}v1'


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
    if k==92:
        assert src['reach.json']==upstream
    age,first=cfg['age'],cfg['first']
    before,old_proof=dict(src),dict(proof)
    digest=sha256(entry).hexdigest()
    prev=sha256(src['reach.json']).hexdigest()
    src['reach.json']=entry
    extra={'far_parent.py','far_initial.py'}
    for f in extra:
        src[f]=(HERE/f).read_bytes()
    original_dataset='forcebag' if tag=='forcefresh' else 'forceback'
    edit(src,'more_plan.py',(prev,digest),('from force_post_parent import','from far_parent import'),
         (f"assert RECEIPT['dataset']=='{original_dataset}'",
          f"assert RECEIPT['dataset']=='{tag}' and _cfg['age']=={age}"),
         ('SEEDS=(82,83)',f'SEEDS=({first},{first+1})'),
         ('range(89000,92001,1000)',f'range({age+1000},{age+4001},1000)'))
    edit(src,'search_trial.py',('88,000',f'{age:,}'),('self.first==82',f'self.first=={first}'))
    edit(src,'grow_source.py',('(80,81)',f'({first-2},{first-1})'))
    edit(src,'pool_schedule.py',('88k state',f'{k}k state'))
    edit(src,'pool_runtime.py',('84k state',f'{k}k state'))
    changes={88000:age,88001:age+1,88036:age+36,89000:age+1000,89001:age+1001,
             35000:age-53000,35036:age-53000+36,1088000:cfg['offset'],
             1760020:cfg['steps'],17563779072:cfg['count']}
    shift(src,['grow_source.py','pool_schedule.py','flow_fit.py','search_trial.py'],changes)
    edit(proof,'more_state.py',(BASE[tag],rev),('S82U',f'S{first}U'))
    edit(proof,'more_transfer.py',("'twin92"+tag+"'",f"'far{k+4}{tag}'"))
    edit(proof,'more_audit.py',(prev,digest),
         (sha256(before['flow_fit.py']).hexdigest(),sha256(src['flow_fit.py']).hexdigest()))
    shift(proof,['more_state.py','more_audit.py','more_transfer.py','test_more_state.py'],
          {**changes,82:first,83:first+1})
    assert set(src)-set(before)==extra
    assert {f for f in before if src[f]!=before[f]}=={
        'pool_schedule.py','flow_fit.py','search_trial.py','more_plan.py','pool_runtime.py','grow_source.py','reach.json'}
    assert set(proof)==set(old_proof) and {f for f in proof if proof[f]!=old_proof[f]}=={
        'more_state.py','more_audit.py','more_transfer.py','test_more_state.py'}
    assert ('return_state.py' in src)==('return_index.py' in src)==(tag=='forcestay')
    assert ('clock_state.py' in src)==('clock_index.py' in src)==False
    assert sha256(src['starts.json']).hexdigest()==COPIES
    return src,proof


def files(tag,k,rev):
    start,_=names(tag,k)
    for f in ('FAR_FORCE_CN.md','far_parent.py','far_build.py','dense_build.py','far_initial.py','restart_initial.py'):
        pinned(f,rev)
    entry=pinned(start,rev)
    data=json.loads(entry)
    validate(data)
    if k==92:
        upstream=original(tag)[0]['reach.json']
    else:
        upstream=pinned(names(tag,k-4)[0],rev)
        assert upstream==pinned(names(tag,k-4)[0],data['code'])
        assert pinned('far_build.py',data['code'])==pinned('far_build.py',rev)
    prefix=ARMS[tag]+'GrowplainS'+str(phase(k)['first']-2)+'U'
    for n,field in ((36,'pilot'),(4000,'audit')):
        b=pinned(prefix+str(n)+'.json',rev)
        assert sha256(b).hexdigest()==data[field]
        r=json.loads(b)
        assert r['updates']==n and r['code']==data['code'] and not r['solver_faults']
        assert r['parent']==data['previous'] and r['bank']==data['bank']
        assert r['reference']['copies']==COPIES and r['reference']['dataset']=='forcebag'
        assert r['reference'].get('recovery')==(None if tag=='forcefresh' else tag)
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
