"""Cross the sealed M/MR data loaders with either of two audited 88k parents.

Take all data selection and replay logic from the two earlier experiments verbatim.
The 88k restart handoff and time schedule come from the unmodified P 88k release.
"""
from pathlib import Path
from hashlib import sha256
import json,sys,subprocess,re
from dense_build import HERE,write,edit,BAGS
from twin_parent import validate,ARMS

RELEASE={
 'bag88mildbagv1':'f241b43a45f5479d3717543fcfab45e01a82fa85a9e11f5e38380cc284dec3a6',
 'bag88backmildv1':'1740e478bb9e0ccace3dd6b75b0e99ebe0ce1b557d354017e4bef56f187e2264',
 'reachgrowplain88v1':'0801a3ad6cc38184ab1542bf2ad1b74b88def634e850349cbbede2d662dd5414',
 'auditreachgrowplain88v1r1':'e87132705da002621c392746a0c5d9011f63bf5fe2e74dc83d2f281c0fbb19a6',
}
TAGS={'mildbag':'Mildbag','backmild':'Backmild'}


def checked(name,directory):
    content=Path(name+'.sha').read_bytes()
    assert sha256(content).hexdigest()==RELEASE[name]
    selected={}
    for line in content.decode().splitlines():
        sha,f=line.split()
        if not f.startswith(directory+'/'):
            continue
        b=Path(f).read_bytes()
        assert sha256(b).hexdigest()==sha
        selected[f[len(directory)+1:]]=b
    assert selected
    return selected


def gate(root):
    f=root/'returnFull88.json'
    r=json.loads(f.read_bytes())
    assert r['family']==len(r['items'])==25 and r['seed']==97848
    assert r['trials']==102400 and r['slots']==37530
    assert set(r['inputs'])=={f'returnPoint{a}.json' for a in range(85,89)}
    for path,h in r['inputs'].items():
        assert sha256((root/path).read_bytes()).hexdigest()==h
    for name in ('MR_M_mean','MR_P_mean'):
        v=r['items'][name]
        assert v['direction']=='positive' and 0<v['joint'][0]<=v['pp']<=v['joint'][1]
    return sha256(f.read_bytes()).hexdigest()


def files(tag,rev):
    assert tag in ARMS and re.fullmatch('[0-9a-f]{40}',rev)
    parent,use=ARMS[tag]
    base='backmild' if use else 'mildbag'
    source='bag88'+base+'v1'
    src=checked(source,source)
    proof=checked(source,'audit'+source+'r1')
    plain=checked('reachgrowplain88v1','reachgrowplain88v1')
    audit=checked('auditreachgrowplain88v1r1','auditreachgrowplain88v1r1')
    start='next97'+parent+'88.json'
    for path in ('twin_parent.py','twin_build.py','RETURN_CROSS_CN.md','returnFull88.json',
                 'dense_build.py',start):
        assert (HERE/path).read_bytes()==subprocess.check_output(
            ['git','-C',str(HERE),'show',rev+':official/'+path])
    gate(HERE)
    entry=(HERE/start).read_bytes()
    digest=sha256(entry).hexdigest()
    data=json.loads(entry)
    validate(data)
    assert data['dataset']==parent and sha256(src['starts.json']).hexdigest()==BAGS['mildbag']
    before=dict(src)
    old=sha256(plain['reach.json']).hexdigest()

    # Use the 88k parent checks and the original M law for its last committed risk table.
    for k in ('more_plan.py','pool_schedule.py','flow_fit.py','grow_source.py'):
        src[k]=plain[k]
    src['reach.json']=entry
    src['twin_parent.py']=(HERE/'twin_parent.py').read_bytes()
    edit(src,'more_plan.py',(old,digest),('from reach_parent import','from twin_parent import'),
         ('_cfg=validate(RECEIPT)',f"_cfg=validate(RECEIPT)\nassert RECEIPT['dataset']=='{parent}'"))
    edit(src,'grow_source.py',("    p,q=score_table(bank['cells'],risk['scores'])",
                               "    from dense_bag import score_table as initial_table\n    p,q=initial_table(bank['cells'],risk['scores'])"))
    edit(src,'search_trial.py',('84,000','88,000'),('self.first==80','self.first==82'),
         ('current_learning_iteration==84001','current_learning_iteration==88001'),
         (f"else '{TAGS[base]}'",f"else '{tag.capitalize()}'"))
    assert set(k for k in before if src[k]!=before[k])=={
        'more_plan.py','pool_schedule.py','flow_fit.py','grow_source.py','search_trial.py','reach.json'}
    assert set(src)-set(before)=={'twin_parent.py'}
    assert set(src)-set(plain)==({'starts.json','dense_pin.py','dense_bag.py','twin_parent.py'}|
                                 ({'return_index.py','return_state.py'} if use else set()))
    # None of the PPO, simulation or new-segment data handling modules depend on the parent.
    for k in ('test_more_state.py','more_state.py','more_audit.py','more_transfer.py'):
        proof[k]=audit[k]
    edit(proof,'more_state.py',("TRAIN='ca85061c5b88f49a4369e77dfc3857e8aa1e7bdf'",f"TRAIN='{rev}'"),
         ('Search{name.capitalize()}',tag.capitalize()+'{name.capitalize()}'))
    edit(proof,'more_transfer.py',("'reach92'",f"'twin92{tag}'"))
    extra=f"dataset='mildbag',copies='{BAGS['mildbag']}',"
    if use:
        extra+=f"recovery='{tag}',"
    edit(proof,'more_audit.py',(old,digest),('from pool_catalog import check,score_table',
         'from pool_catalog import check\nfrom dense_bag import score_table'),
         ('ref.update(model=',f'ref.update({extra}model='))
    return src,proof


if __name__=='__main__':
    tag,rev,op=sys.argv[1:]
    assert op in ('create','check')
    train,proof=files(tag,rev)
    dest='twin92'+tag+'v1'
    print(json.dumps(dict(tag=tag,rev=rev,origin=RELEASE,gate=gate(HERE),
                    train=write(Path(dest),train,op=='create'),
                    audit=write(Path('audit'+dest+'r1'),proof,op=='create')),sort_keys=True,indent=2))
