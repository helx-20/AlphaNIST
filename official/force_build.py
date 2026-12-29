"""Derive the C and CR jobs by replacing the integer data file in the M and MR jobs."""
import json
import re
import sys
import subprocess
from pathlib import Path
from dense_build import BASE,HERE,BAGS,edit,write,sha,files as original
from return_build import files as recovered
from force_constants import DATASET,DIGEST,ACTOR
CERT='66cd7738517028cf0e26b68ccada6f673edbac3e809614cf3cb779d1cbf4ec55'
FORCE='d47f681610f5b91155d1bbe374b09e03755dbf1357f8969ed1270a6e2f21a83e'

ARMS={'forcebag':DATASET,'forceback':DATASET}
INPUTS=['force_build.py','force_initial.py','force_constants.py','force_pick.py','restart_initial.py',
        'return_build.py','dense_build.py','FORCE_DATA_CN.md','force105starts.json']


def files(tag,rev):
    assert tag in ARMS and re.fullmatch('[0-9a-f]{40}',rev)
    for k in INPUTS:
        assert (HERE/k).read_bytes()==subprocess.check_output(['git','-C',str(HERE),'show',rev+':official/'+k])
    payload=(HERE/'force105starts.json').read_bytes()
    assert sha(payload)==DIGEST and sha((HERE/'FORCE_DATA_CN.md').read_bytes())==CERT
    new=json.loads(payload)
    assert new['certificate']==CERT and new['array']==FORCE and new['tag']==DATASET
    assert new['actor']==ACTOR and new['extra']==1
    recovered_start=tag=='forceback'
    base='backmild' if recovered_start else 'mildbag'
    src,proof=(recovered if recovered_start else original)(base,rev)
    before,audit=dict(src),dict(proof)
    previous=json.loads(src['starts.json'])
    assert sha(src['starts.json'])==BAGS['mildbag']
    assert set(new)==set(previous)|{'certificate'}
    assert {k for k in previous if new[k]!=previous[k]}=={'tag','copies','array','table','ratio'}
    src['starts.json']=payload
    for f in ('force_initial.py','force_constants.py','restart_initial.py'):
        assert f not in src
        src[f]=(HERE/f).read_bytes()
    edit(src,'dense_bag.py',("REPEATS={'mildbag':1,'deepbag':7}","REPEATS={'mildbag':1,'deepbag':7,'forcebag':1}"))
    edit(src,'dense_pin.py',("TAG='mildbag'","TAG='forcebag'"),(BAGS['mildbag'],DIGEST))
    edit(src,'search_trial.py',("'"+base.capitalize()+"'","'"+tag.capitalize()+"'"))
    edit(proof,'more_state.py',(base.capitalize()+'{',tag.capitalize()+'{'))
    edit(proof,'more_transfer.py',("'bag88"+base+"'","'bag88"+tag+"'"))
    edit(proof,'more_audit.py',("dataset='mildbag'","dataset='forcebag'"),(BAGS['mildbag'],DIGEST))
    if recovered_start:
        edit(proof,'more_audit.py',("recovery='backmild'","recovery='forceback'"))
    assert {k for k in before if before[k]!=src[k]}=={'search_trial.py','dense_bag.py','dense_pin.py','starts.json'}
    assert set(src)-set(before)=={'force_initial.py','force_constants.py','restart_initial.py'}
    assert set(proof)==set(audit) and {k for k in audit if audit[k]!=proof[k]}=={
        'more_state.py','more_transfer.py','more_audit.py'}
    assert ('return_state.py' in src)==('return_check.py' in proof)==recovered_start
    return src,proof


def build(tag,rev,create):
    src,proof=files(tag,rev)
    dest='bag88'+tag+'v1'
    return dict(tag=tag,rev=rev,base=BASE,bag=ARMS[tag],
                train=write(Path(dest),src,create),audit=write(Path('audit'+dest+'r1'),proof,create))


if __name__=='__main__':
    tag,rev,op=sys.argv[1:]
    assert op in ('create','check')
    print(json.dumps(build(tag,rev,op=='create'),sort_keys=True,indent=2))
