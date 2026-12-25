"""Adapt the independent 72k fork audit to its exact 76k child and restart."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from price_resume import build as training
from renew_build import build as previous,RECEIPT
from renew_review import PRICE_TRAIN,files as verifier

TRAIN='e7fe71194c084dadb396e8c7138ce73d537b633b'


def files(pin):
    repo=Path(__file__).resolve().parents[1]
    r=training(repo,pin,False)
    with TemporaryDirectory() as tmp:
        prior=Path(tmp)/'renew'
        previous(repo,prior,'price','price',20,True)
        data={k:v.decode() for k,v in verifier(prior,'price').items()}
    parent=json.loads((pin/'reach.json').read_bytes())
    orig=json.loads((pin/'score_origin.json').read_bytes())
    assert parent['previous']==orig['actor']
    def change(k,a,b,num=1):
        assert data[k].count(a)==num,(k,a,data[k].count(a))
        data[k]=data[k].replace(a,b)
    state='more_state.py'
    change(state,PRICE_TRAIN,TRAIN)
    change(state,'SEEDS=(74,75)','SEEDS=(76,77)')
    change(state,'S74U','S76U')
    change(state,'72000','76000',8)
    change(state,'72001','76001',2)
    change(state,'1440020 13369475072','1520020 14418051072')
    msg='PRICE_ORIGIN '+orig['model']+' '+parent['model']+' '+orig['table']+' '+parent['table']
    change(state,'            assert RULE==TAG and LIMIT==20',
           f"            assert RULE==TAG=='price' and LIMIT==20\n            assert lines.count('{msg}')==2")
    export='more_transfer.py'
    change(export,'72036','76036',2)
    change(export,'19036','23036')
    change(export,"'renew76price'","'renew80price'")
    audit='more_audit.py'
    change(audit,RECEIPT,r['anchors'])
    change(audit,'367fbac2853316486fccba259ab07b0d1cbac3ba238f82baec15de9fc46c7f9b',r['sha']['flow_fit.py'])
    change(audit,',74,',',76,',3)
    change(audit,'age=72000+n','age=76000+n')
    change(audit,'19000,.006','23000,.006')
    change(audit,'==1440020','==1520020')
    change(audit,'454731+576000+', '454731+704000+')
    # The two policies and their risk tables have diverged. Compare only the
    # reset uniforms. The two archived baseline runs used different GPU action streams.
    k='renew_check.py'
    a=data[k].index('def align(data):')
    b=data[k].index('def lengths(',a)
    data[k]=data[k][:a]+"""def align(data):
    from more_plan import RECEIPT
    n=data['updates']
    path=Path(f'SearchGrowplainS76U{n}.json')
    base=json.loads(path.read_bytes())
    assert base['log']==digest(path.with_suffix('.log'))
    for k in ('sim','age','entropy_on','entropy_off','bank','ticks'):
        assert base[k]==data[k],k
    assert data['rule']==RULE and data['center']==CENTER and data['fit']==FIT
    assert data['entropy_off']==0 and data['entropy_on']==n
    assert data['start']==data['parent']==RECEIPT['actor']
    assert data['initial_lr']==RECEIPT['lr'] and data['start']!=base['start']
    for key in ('table','ratio','risk','model'):
        assert data['reference'][key]==RECEIPT[key]
    assert base['reference']['sha']==data['reference']['sha']
    assert [x[0] for x in data['first']]==[x[0] for x in base['first']]
    refs={}
    for count in (36,4000):
        p=Path(f'SearchGrowplainS76U{count}.json')
        d=json.loads(p.read_bytes())
        assert d['log']==digest(p.with_suffix('.log')) and d['updates']==count
        assert d['first']==base['first'] and d['initial']==base['initial']
        refs[count]=d['actions']
    paired=[]
    for j,(a,b) in enumerate(zip(data['actions'],base['actions'],strict=True)):
        assert a['seed']==b['seed']==76+j and len(a['actions'])==len(b['actions'])==32
        for v in (a,refs[36][j],refs[4000][j]):
            assert v['seed']==76+j and len(v['before'])==len(v['after'])==32
            assert v['before'][1:]==v['after'][:-1] and v['update']==v['after'][-1]
        matched=[num for num,ref in refs.items()
                 if all(a[k]==ref[j][k] for k in ('before','after','update'))]
        assert len(matched)==1
        c={k:sum(x==y for x,y in zip(a[k],b[k],strict=True)) for k in ('before','after','actions')}
        c.update(seed=a['seed'],reference_steps=matched[0],same_stream=matched[0]==n)
        paired.append(c)
    if n!=36:
        pilot=json.loads(Path('RenewPriceS76U36.json').read_bytes())
        assert pilot['first']==data['first'] and pilot['initial']==data['initial']
        for a,b,c in zip(data['actions'],pilot['actions'],paired,strict=True):
            assert a['seed']==b['seed']
            c['matches_own_pilot']=a['before'][0]==b['before'][0]
            if c['matches_own_pilot']:
                assert all(a[k]==b[k] for k in ('before','after','update'))
                assert a['actions'][0]==b['actions'][0]
    return dict(control=digest(path),equal_counts=paired)


"""+data[k][b:]
    for k,v in data.items():
        ast.parse(v,filename=k)
    return {k:v.encode() for k,v in data.items()}


def build(dest,pin,create):
    body=files(pin)
    if create:
        dest.mkdir()
        for name,data in body.items():
            with (dest/name).open('xb') as f:
                f.write(data)
    assert {p.name:p.read_bytes() for p in dest.iterdir() if p.is_file()}==body
    assert not any(p.is_dir() and p.name!='__pycache__' for p in dest.iterdir())
    return {k:sha256(b).hexdigest() for k,b in body.items()}


if __name__=='__main__':
    assert len(sys.argv)==4 and sys.argv[-1] in ('check','create')
    print(json.dumps(build(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]=='create'),indent=2))
