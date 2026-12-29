"""Derive XR by changing only the initial-state data of the eight-step recovery arm."""
import json
import re
import sys
import subprocess
from pathlib import Path
from dense_build import BASE,HERE,BAGS,edit,write,sha,files as original
from return_build import files as recovered
from boost_constants import DATASET,DIGEST,ACTOR
CERT='f258e963c119a97d6e1e8970760808b67f4e638a69308a320e24c71b08560ed9'
BOOST='313c0c69862a2f89123bf53180c625a7d96efdf4d2abece8bec99c8455a36d4b'

ARMS={'boostback':DATASET}
INPUTS=['boost_build.py','boost_initial.py','boost_constants.py','boost_pick.py','force_pick.py','restart_initial.py',
        'return_build.py','dense_build.py','BOOST_DATA_CN.md','boost105starts.json']


def files(tag,rev):
    assert tag in ARMS and re.fullmatch('[0-9a-f]{40}',rev)
    for k in INPUTS:
        assert (HERE/k).read_bytes()==subprocess.check_output(['git','-C',str(HERE),'show',rev+':official/'+k])
    payload=(HERE/'boost105starts.json').read_bytes()
    assert sha(payload)==DIGEST and sha((HERE/'BOOST_DATA_CN.md').read_bytes())==CERT
    new=json.loads(payload)
    assert new['certificate']==CERT and new['array']==BOOST and new['tag']==DATASET
    assert new['actor']==ACTOR and new['extra']==7
    recovered_start=tag=='boostback'
    base='backdeep' if recovered_start else 'deepbag'
    src,proof=(recovered if recovered_start else original)(base,rev)
    before,audit=dict(src),dict(proof)
    previous=json.loads(src['starts.json'])
    assert sha(src['starts.json'])==BAGS['deepbag']
    assert set(new)==set(previous)|{'certificate'}
    assert {k for k in previous if new[k]!=previous[k]}=={'tag','copies','array','table','ratio'}
    src['starts.json']=payload
    for f in ('boost_initial.py','boost_constants.py','restart_initial.py'):
        assert f not in src
        src[f]=(HERE/f).read_bytes()
    edit(src,'dense_bag.py',("REPEATS={'mildbag':1,'deepbag':7}","REPEATS={'mildbag':1,'deepbag':7,'boostbag':7}"))
    edit(src,'dense_pin.py',("TAG='deepbag'","TAG='boostbag'"),(BAGS['deepbag'],DIGEST))
    edit(src,'search_trial.py',("'"+base.capitalize()+"'","'"+tag.capitalize()+"'"))
    edit(proof,'more_state.py',(base.capitalize()+'{',tag.capitalize()+'{'))
    edit(proof,'more_transfer.py',("'bag88"+base+"'","'bag88"+tag+"'"))
    edit(proof,'more_audit.py',("dataset='deepbag'","dataset='boostbag'"),(BAGS['deepbag'],DIGEST))
    if recovered_start:
        edit(proof,'more_audit.py',("recovery='backdeep'","recovery='boostback'"))
    assert {k for k in before if before[k]!=src[k]}=={'search_trial.py','dense_bag.py','dense_pin.py','starts.json'}
    assert set(src)-set(before)=={'boost_initial.py','boost_constants.py','restart_initial.py'}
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
