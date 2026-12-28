"""Carry the three original 88-92k jobs forward. Only enrollment and absolute time change."""
import ast
from hashlib import sha256
import json,re,subprocess,sys
from pathlib import Path
from dense_build import HERE,edit,write
from long_parent import ARMS,connect,phase,validate,law,CODE88,TWINS

RELEASE={
 'reachgrowplain88v1':'0801a3ad6cc38184ab1542bf2ad1b74b88def634e850349cbbede2d662dd5414',
 'auditreachgrowplain88v1r1':'e87132705da002621c392746a0c5d9011f63bf5fe2e74dc83d2f281c0fbb19a6',
 'twin92stayfreshv1':'0b7cd1814f40e138a09c066433f4e17729097d54bf3908420a16a3d83a913fc9',
 'twin92staybackv1':'322b581b916f31a04e497fa5c033c3882c7e69052187781c3d5650a268828511',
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
    base='reachgrowplain88v1' if tag=='plain' else 'twin92'+tag+'v1'
    proof='audit'+base+'r1'
    return checked(base,base),checked(proof if tag=='plain' else base,proof)


def names(tag,k):
    assert tag in ARMS and k in (92,96)
    return f'next103{tag}{k}.json',f'long{k+4}{tag}v1'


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
    extra={'long_parent.py','long_initial.py','restart_initial.py'}
    for f in extra:
        src[f]=(HERE/f).read_bytes()
    old='reach_parent' if tag=='plain' else 'twin_parent'
    test="" if tag=='plain' else "\nassert RECEIPT['dataset']=='"+('backmild' if tag=='stayback' else 'mildbag')+"'"
    edit(src,'more_plan.py',(prev,digest),('from '+old+' import','from long_parent import'),
         ('_cfg=validate(RECEIPT)'+test,f"_cfg=validate(RECEIPT)\nassert RECEIPT['dataset']=='{tag}' and _cfg['age']=={age}"),
         ('SEEDS=(82,83)',f'SEEDS=({first},{first+1})'),
         ('range(89000,92001,1000)',f'range({age+1000},{age+4001},1000)'))
    edit(src,'search_trial.py',('88,000',f'{age:,}'),('self.first==82',f'self.first=={first}'))
    edit(src,'grow_source.py',('(80,81)',f'({first-2},{first-1})'))
    edit(src,'pool_schedule.py',('88k state',f'{k}k state'))
    edit(src,'pool_runtime.py',(('88' if tag=='plain' else '84')+'k state',f'{k}k state'))
    changes={88000:age,88001:age+1,88036:age+36,89000:age+1000,89001:age+1001,
             35000:age-53000,35036:age-53000+36,1088000:cfg['offset'],
             1760020:cfg['steps'],17563779072:cfg['count']}
    shift(src,['grow_source.py','pool_schedule.py','flow_fit.py','search_trial.py'],changes)
    edit(proof,'more_state.py',(CODE88 if tag=='plain' else TWINS,rev),('S82U',f'S{first}U'))
    route='reach92' if tag=='plain' else 'twin92'+tag
    edit(proof,'more_transfer.py',("'"+route+"'",f"'long{k+4}{tag}'"))
    edit(proof,'more_audit.py',(prev,digest),
         (sha256(before['flow_fit.py']).hexdigest(),sha256(src['flow_fit.py']).hexdigest()))
    shift(proof,['more_state.py','more_audit.py','more_transfer.py','test_more_state.py'],
          {**changes,82:first,83:first+1})
    assert set(src)-set(before)==extra
    assert {f for f in before if src[f]!=before[f]}=={
        'pool_schedule.py','flow_fit.py','search_trial.py','more_plan.py','pool_runtime.py','grow_source.py','reach.json'}
    assert set(proof)==set(old_proof) and {f for f in proof if proof[f]!=old_proof[f]}=={
        'more_state.py','more_audit.py','more_transfer.py','test_more_state.py'}
    assert ('return_index.py' in src)==('return_state.py' in src)==law(tag)['recovery']
    assert ('starts.json' in src)==(tag!='plain')
    if tag!='plain':
        assert sha256(src['starts.json']).hexdigest()==law(tag)['copies']
    return src,proof


def files(tag,k,rev):
    start,_=names(tag,k)
    for f in ('LONG_RUN_CN.md','long_parent.py','long_build.py','dense_build.py','long_initial.py','restart_initial.py'):
        pinned(f,rev)
    entry=pinned(start,rev)
    data=json.loads(entry)
    validate(data)
    if k==92:
        upstream=original(tag)[0]['reach.json']
    else:
        upstream=pinned(names(tag,92)[0],rev)
        assert upstream==pinned(names(tag,92)[0],data['code'])
        assert pinned('long_build.py',data['code'])==pinned('long_build.py',rev)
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
