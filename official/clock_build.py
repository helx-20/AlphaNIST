"""Seal two archive-clock variants on top of the earlier D eight-step arm."""
import ast
import json
from pathlib import Path
import re
import subprocess
import sys
from dense_build import BASE,HERE,edit,write
from return_build import files as earlier

ARMS={'holdfour':False,'stepwise':True}


def files(tag,rev):
    assert tag in ARMS and re.fullmatch('[0-9a-f]{40}',rev)
    for f in ('clock_build.py','clock_index.py','clock_state.py','clock_check.py','RETRY_CLOCK_CN.md'):
        assert subprocess.check_output(['git','-C',str(HERE),'show',rev+':official/'+f])==(HERE/f).read_bytes()
    adaptive=ARMS[tag]
    train,audit=earlier('backdeep',rev)
    old,cross=dict(train),dict(audit)
    for items,names in ((train,['index','state']),(audit,['check'])):
        for name in names:
            key='clock_'+name+'.py'
            items.pop('return_'+name+'.py')
            items[key]=(HERE/key).read_bytes()
            ast.parse(items[key].decode())
    edit(train,'search_trial.py',("'Backdeep'","'"+tag.capitalize()+"'"))
    edit(train,'commit_guard.py',('from return_state import Recovery','from clock_state import Recovery'),
         ('recovery=Recovery(target)',f'recovery=Recovery(target,{adaptive})'),
         ('recovery.complete(ticks,slots,tree_age,done,fail,out[0])',
          'recovery.complete(ticks,slots,tree_age,done,fail,out[0],done & ~(success & ~fail))'))
    edit(train,'flow_paths.py',('prior<=CAP-8','prior<=CAP-2'))
    edit(audit,'more_state.py',('Backdeep{',tag.capitalize()+'{'))
    edit(audit,'more_transfer.py',("'bag88backdeep'","'bag88"+tag+"'"))
    edit(audit,'more_audit.py',("recovery='backdeep'",f"recovery='{tag}'"))
    edit(audit,'global_replay.py',('from return_check import Check','from clock_check import Check'),
         ("check=Check(tape['recovery'],d['seed'],WIDTH,tasks,at,labels)",
          f"check=Check(tape['recovery'],d['seed'],WIDTH,tasks,at,labels,{adaptive})"))
    assert {k for k in old.keys()&train.keys() if old[k]!=train[k]}=={
        'search_trial.py','commit_guard.py','flow_paths.py'}
    assert {k for k in cross.keys()&audit.keys() if cross[k]!=audit[k]}=={
        'global_replay.py','more_state.py','more_transfer.py','more_audit.py'}
    return train,audit


if __name__=='__main__':
    tag,rev,op=sys.argv[1:]
    assert op in ('create','check')
    train,audit=files(tag,rev)
    dest='bag88'+tag+'v1'
    print(json.dumps(dict(tag=tag,rev=rev,base=BASE,bag='deepbag',adaptive=ARMS[tag],
                     train=write(Path(dest),train,op=='create'),
                     audit=write(Path('audit'+dest+'r1'),audit,op=='create')),sort_keys=True,indent=2))
