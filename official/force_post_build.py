"""Continue C/CR at 88k with the exact same on-disk training data and a fresh cache."""
from pathlib import Path
from hashlib import sha256
import json,sys,subprocess,re
from dense_build import HERE,write,edit
from force_post_parent import validate,ARMS,DATA,CODE

RELEASE={
 'bag88forcebagv1':'99aaa36a677ceae99bb734e3368e8eb7337d24c587967bf3a526a4a03dfcd01c',
 'bag88forcebackv1':'62a513743658f5df9522edba193d9c82b240451b66eac76df43e4966c4f41047',
 'reachgrowplain88v1':'0801a3ad6cc38184ab1542bf2ad1b74b88def634e850349cbbede2d662dd5414',
 'auditreachgrowplain88v1r1':'e87132705da002621c392746a0c5d9011f63bf5fe2e74dc83d2f281c0fbb19a6',
}
TAGS={'forcebag':'Forcebag','forceback':'Forceback'}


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
    assert sha256((root/'force105starts.json').read_bytes()).hexdigest()==DATA
    return sha256((root/'FORCE_DATA_CN.md').read_bytes()).hexdigest()


def files(tag,rev):
    assert tag in ARMS and re.fullmatch('[0-9a-f]{40}',rev)
    parent,use=ARMS[tag]
    base='forceback' if use else 'forcebag'
    assert parent==base
    source='bag88'+base+'v1'
    src=checked(source,source)
    proof=checked(source,'audit'+source+'r1')
    plain=checked('reachgrowplain88v1','reachgrowplain88v1')
    audit=checked('auditreachgrowplain88v1r1','auditreachgrowplain88v1r1')
    start='next97'+parent+'88.json'
    previous=parent.capitalize()+'GrowplainS80U'
    for path in ('force_post_parent.py','force_post_build.py','FORCE_DATA_CN.md','force105starts.json',
                 'dense_build.py',start,previous+'36.json',previous+'4000.json'):
        assert (HERE/path).read_bytes()==subprocess.check_output(
            ['git','-C',str(HERE),'show',rev+':official/'+path])
    gate(HERE)
    entry=(HERE/start).read_bytes()
    digest=sha256(entry).hexdigest()
    data=json.loads(entry)
    validate(data)
    for n,field in ((36,'pilot'),(4000,'audit')):
        receipt=(HERE/(previous+str(n)+'.json')).read_bytes()
        assert sha256(receipt).hexdigest()==data[field]
        r=json.loads(receipt)
        assert r['code']==CODE and r['stem']==previous+str(n) and r['updates']==n
        assert r['reference']['copies']==DATA and r['reference']['dataset']=='forcebag'
        assert r['reference'].get('recovery')==('forceback' if use else None)
        assert not r['solver_faults'] and r['parent']==data['previous'] and r['bank']==data['bank']
        assert (r['entropy_on'],r['entropy_off'])==(n,0) and r['total']['steps']==n*262144
        if n==4000:
            assert r['model']['sha']==data['actor'] and r['lr']==data['lr']
            assert r['refresh'][-1]['sha']==data['risk']
            assert [x['record'] for x in r['ranks']]==data['records']
    assert data['dataset']==parent and sha256(src['starts.json']).hexdigest()==DATA
    before=dict(src)
    old=sha256(plain['reach.json']).hexdigest()

    # Use the 88k parent checks and the same contact-weighted rule for its last committed risk table.
    for k in ('more_plan.py','pool_schedule.py','flow_fit.py','grow_source.py'):
        src[k]=plain[k]
    src['reach.json']=entry
    src['force_post_parent.py']=(HERE/'force_post_parent.py').read_bytes()
    edit(src,'more_plan.py',(old,digest),('from reach_parent import','from force_post_parent import'),
         ('_cfg=validate(RECEIPT)',f"_cfg=validate(RECEIPT)\nassert RECEIPT['dataset']=='{parent}'"))
    edit(src,'grow_source.py',("    p,q=score_table(bank['cells'],risk['scores'])",
                               "    from dense_bag import score_table as initial_table\n    p,q=initial_table(bank['cells'],risk['scores'])"))
    edit(src,'search_trial.py',('84,000','88,000'),('self.first==80','self.first==82'),
         ('current_learning_iteration==84001','current_learning_iteration==88001'),
         (f"else '{TAGS[base]}'",f"else '{tag.capitalize()}'"))
    edit(src,'restart_initial.py',("'stayback':82","'stayback':82,'forcefresh':82,'forcestay':82"))
    assert set(k for k in before if src[k]!=before[k])=={
        'more_plan.py','pool_schedule.py','flow_fit.py','grow_source.py','search_trial.py','reach.json','restart_initial.py'}
    assert set(src)-set(before)=={'force_post_parent.py'}
    assert set(src)-set(plain)==({'starts.json','dense_pin.py','dense_bag.py','force_post_parent.py',
                                  'force_initial.py','force_constants.py','restart_initial.py'}|
                                 ({'return_index.py','return_state.py'} if use else set()))
    # None of the PPO, simulation or new-segment data handling modules depend on the parent.
    for k in ('test_more_state.py','more_state.py','more_audit.py','more_transfer.py'):
        proof[k]=audit[k]
    edit(proof,'more_state.py',("TRAIN='ca85061c5b88f49a4369e77dfc3857e8aa1e7bdf'",f"TRAIN='{rev}'"),
         ('Search{name.capitalize()}',tag.capitalize()+'{name.capitalize()}'))
    edit(proof,'more_transfer.py',("'reach92'",f"'twin92{tag}'"))
    extra=f"dataset='forcebag',copies='{DATA}',"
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
