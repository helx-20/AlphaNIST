"""Continue three sealed 100k branches. All data and optimizer paths remain identical."""
from hashlib import sha256
import json,sys
from pathlib import Path
from dense_build import HERE,edit,write
from seven_build import pinned,shift
from road_parent import ARMS,ENTRY,connect,phase,validate,law,COPIES

RELEASE={
    'long100plainv1': '89a777a131e0e7225b38da337b40d3e247b1874622e0fbcc3d924db5e0f0bf53',
    'seven100backdeepv1': '3353fe52f37733cad8a3612fcf7c9c71016d221cc69c4adf4f240015fb29ff20',
    'seven100stepwisev1': '492476c33c1ac704714ab798bde325c6bf79ebe4112dadfb634252f3b2dec8d3'
}
BASES=(100,104,108,112)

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
    base=('long' if tag=='plain' else 'seven')+'100'+tag+'v1'
    return checked(base,base),checked(base,'audit'+base+'r1')


def names(tag,k):
    assert tag in ARMS and k in BASES
    return f'road117{tag}{k}.json',f'road{k+4}{tag}v1'


def advance(tag,k,rev,entry,upstream):
    src,proof=original(tag)
    data=json.loads(entry)
    cfg=connect(data,upstream)
    assert cfg==phase(k) and data['dataset']==tag
    if k==100:
        assert src['reach.json']==upstream
    age,first=cfg['age'],cfg['first']
    before,old_proof=dict(src),dict(proof)
    digest=sha256(entry).hexdigest()
    prev=sha256(src['reach.json']).hexdigest()
    src['reach.json']=entry
    old='long' if tag=='plain' else 'seven'
    extra={'road_parent.py','road_initial.py'}
    for f in extra:
        src[f]=(HERE/f).read_bytes()
    assert src['restart_initial.py']==(HERE/'restart_initial.py').read_bytes()
    edit(src,'more_plan.py',(prev,digest),('from '+old+'_parent import','from road_parent import'),
         ("_cfg['age']==96000",f"_cfg['age']=={age}"),('SEEDS=(86,87)',f'SEEDS=({first},{first+1})'),
         ('range(97000,100001,1000)',f'range({age+1000},{age+4001},1000)'))
    edit(src,'search_trial.py',('96,000',f'{age:,}'),('self.first==86',f'self.first=={first}'))
    edit(src,'grow_source.py',('(84,85)',f'({first-2},{first-1})'))
    for name in ('pool_schedule.py','pool_runtime.py'):
        edit(src,name,('96k state',f'{k}k state'))
    changes={96000:age,96001:age+1,96036:age+36,97000:age+1000,97001:age+1001,
             43000:age-53000,43036:age-53000+36,1344000:cfg['offset'],
             1920020:cfg['steps'],19660931072:cfg['count']}
    shift(src,['grow_source.py','pool_schedule.py','flow_fit.py','search_trial.py'],changes)
    edit(proof,'more_state.py',(ENTRY[tag],rev),('S86U',f'S{first}U'))
    edit(proof,'more_transfer.py',("'"+old+"100"+tag+"'",f"'road{k+4}{tag}'"))
    edit(proof,'more_audit.py',(prev,digest),
         (sha256(before['flow_fit.py']).hexdigest(),sha256(src['flow_fit.py']).hexdigest()))
    shift(proof,['more_state.py','more_audit.py','more_transfer.py','test_more_state.py'],
          {**changes,86:first,87:first+1})
    assert set(src)-set(before)==extra
    assert {f for f in before if src[f]!=before[f]}=={
        'pool_schedule.py','flow_fit.py','search_trial.py','more_plan.py','pool_runtime.py','grow_source.py','reach.json'}
    assert set(proof)==set(old_proof) and {f for f in proof if proof[f]!=old_proof[f]}=={
        'more_state.py','more_audit.py','more_transfer.py','test_more_state.py'}
    assert ('return_state.py' in src)==('return_index.py' in src)==(tag=='backdeep')
    assert ('clock_state.py' in src)==('clock_index.py' in src)==(tag=='stepwise')
    assert ('starts.json' in src)==(tag!='plain')
    if tag!='plain':
        assert sha256(src['starts.json']).hexdigest()==COPIES
    return src,proof


def files(tag,k,rev):
    start,_=names(tag,k)
    for f in ('ROAD_PLAN_CN.md','road_parent.py','road_build.py','dense_build.py','road_initial.py',
              'seven_build.py','restart_initial.py'):
        pinned(f,rev)
    entry=pinned(start,rev)
    data=json.loads(entry)
    validate(data)
    if k==100:
        upstream=original(tag)[0]['reach.json']
        orig='next103' if tag=='plain' else 'seven97'
        assert pinned(orig+tag+'96.json',data['code'])==upstream
    else:
        upstream=pinned(names(tag,k-4)[0],rev)
        assert upstream==pinned(names(tag,k-4)[0],data['code'])
        for f in ('road_build.py','road_parent.py','road_initial.py','seven_build.py','restart_initial.py'):
            assert pinned(f,data['code'])==pinned(f,rev)
    prefix=ARMS[tag]+'GrowplainS'+str(phase(k)['first']-2)+'U'
    for n,field in ((36,'pilot'),(4000,'audit')):
        b=pinned(prefix+str(n)+'.json',rev)
        assert sha256(b).hexdigest()==data[field]
        r=json.loads(b)
        assert r['updates']==n and r['code']==data['code'] and not r['solver_faults']
        assert r['parent']==data['previous'] and r['bank']==data['bank']
        assert r['reference'].get('copies')==law(tag)['copies']
        if tag!='plain':
            assert r['reference']['dataset']=='deepbag'
        assert r['reference'].get('recovery')==(None if tag=='plain' else tag)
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
