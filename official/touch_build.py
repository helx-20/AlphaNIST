"""Derive B by changing only the initial-state data of the eight-step recovery arm."""
import json
import re
import sys
import subprocess
from pathlib import Path
from dense_build import BASE,HERE,BAGS,edit,write,sha,files as original
from return_build import files as recovered
from touch_constants import DATASET,DIGEST,ACTOR
CERT='734d306e2856f40754ae81300e716f5fe926cf786d146493e7a688fe248e54be'
TOUCH='7ba04c1e274480ece2ae31706d8f6907a64652a45a47e92f85e44f85c5da3b69'

ARMS={'touchback':DATASET}
INPUTS=['touch_build.py','touch_initial.py','touch_constants.py','touch_pick.py','force_pick.py','restart_initial.py',
        'return_build.py','dense_build.py','TOUCH_DATA_CN.md','touch105starts.json']


def files(tag,rev):
    assert tag in ARMS and re.fullmatch('[0-9a-f]{40}',rev)
    for k in INPUTS:
        assert (HERE/k).read_bytes()==subprocess.check_output(['git','-C',str(HERE),'show',rev+':official/'+k])
    payload=(HERE/'touch105starts.json').read_bytes()
    assert sha(payload)==DIGEST and sha((HERE/'TOUCH_DATA_CN.md').read_bytes())==CERT
    new=json.loads(payload)
    assert new['certificate']==CERT and new['array']==TOUCH and new['tag']==DATASET
    assert new['actor']==ACTOR and new['extra']==1
    recovered_start=tag=='touchback'
    base='backmild' if recovered_start else 'mildbag'
    src,proof=(recovered if recovered_start else original)(base,rev)
    before,audit=dict(src),dict(proof)
    previous=json.loads(src['starts.json'])
    assert sha(src['starts.json'])==BAGS['mildbag']
    assert set(new)==set(previous)|{'certificate'}
    assert {k for k in previous if new[k]!=previous[k]}=={'tag','copies','array','table','ratio'}
    src['starts.json']=payload
    for f in ('touch_initial.py','touch_constants.py','restart_initial.py'):
        assert f not in src
        src[f]=(HERE/f).read_bytes()
    edit(src,'dense_bag.py',("REPEATS={'mildbag':1,'deepbag':7}","REPEATS={'mildbag':1,'deepbag':7,'touchbag':1}"))
    edit(src,'dense_pin.py',("TAG='mildbag'","TAG='touchbag'"),(BAGS['mildbag'],DIGEST))
    edit(src,'search_trial.py',("'"+base.capitalize()+"'","'"+tag.capitalize()+"'"))
    edit(proof,'more_state.py',(base.capitalize()+'{',tag.capitalize()+'{'))
    edit(proof,'more_transfer.py',("'bag88"+base+"'","'bag88"+tag+"'"))
    edit(proof,'more_audit.py',("dataset='mildbag'","dataset='touchbag'"),(BAGS['mildbag'],DIGEST))
    if recovered_start:
        edit(proof,'more_audit.py',("recovery='backmild'","recovery='touchback'"))
    assert {k for k in before if before[k]!=src[k]}=={'search_trial.py','dense_bag.py','dense_pin.py','starts.json'}
    assert set(src)-set(before)=={'touch_initial.py','touch_constants.py','restart_initial.py'}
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
