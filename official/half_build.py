"""Allow recoveries from early failures, starting halfway through. Keep the original mixed table."""
from pathlib import Path
import json,sys,re,ast,subprocess
from dense_build import BASE,HERE,BAGS,edit,write,sha
from return_build import files as recovered

ARMS={'shorthalf':False,'shortboth':True}
INPUTS=['half_build.py','half_index.py','half_check.py','half_initial.py','restart_initial.py',
        'return_build.py','dense_build.py','HALF_TRAIN_CN.md']


def files(tag,rev):
    assert tag in ARMS and re.fullmatch('[0-9a-f]{40}',rev)
    for f in INPUTS:
        assert (HERE/f).read_bytes()==subprocess.check_output(['git','-C',str(HERE),'show',rev+':official/'+f])
    wide=ARMS[tag]
    train,audit=recovered('backmild',rev)
    old,proof=dict(train),dict(audit)
    assert sha(train['starts.json'])==BAGS['mildbag']
    for folder,names in [(train,['half_index.py','half_initial.py','restart_initial.py']),
                         (audit,['half_check.py'])]:
        for f in names:
            assert f not in folder
            folder[f]=(HERE/f).read_bytes()
    edit(train,'search_trial.py',("'Backmild'","'"+tag.capitalize()+"'"))
    edit(train,'return_state.py',('from return_index import Index,BACK','from half_index import Index,BACK,frame'),
         ('Index(WIDTH,SIZE,raw.device,target.seed)',f'Index(WIDTH,SIZE,raw.device,target.seed,{wide})'),
         ('src=self.ring[self.phase,keep]','src=self.ring[frame(self.phase,age[keep],self.bank.wide),keep]'),
         ('src[:,73]==age[keep]+1-BACK','src[:,73]==self.bank.clock[slot[keep]]'))
    edit(audit,'more_state.py',('Backmild{',tag.capitalize()+'{'))
    edit(audit,'more_transfer.py',("'bag88backmild'","'bag88"+tag+"'"))
    edit(audit,'more_audit.py',("recovery='backmild'",f"recovery='{tag}'"))
    edit(audit,'global_replay.py',('from return_check import Check','from half_check import Check'),
         ("check=Check(tape['recovery'],d['seed'],WIDTH,tasks,at,labels)",
          f"check=Check(tape['recovery'],d['seed'],WIDTH,tasks,at,labels,{wide})"))
    assert {f for f in old if old[f]!=train[f]}=={'search_trial.py','return_state.py'}
    assert {f for f in proof if proof[f]!=audit[f]}=={
        'global_replay.py','more_state.py','more_transfer.py','more_audit.py'}
    for parts in (train,audit):
        for f,b in parts.items():
            if f.endswith('.py'):
                ast.parse(b.decode())
    return train,audit


if __name__=='__main__':
    tag,rev,op=sys.argv[1:]
    assert op in ('create','check')
    train,audit=files(tag,rev)
    dest='bag88'+tag+'v1'
    print(json.dumps(dict(tag=tag,rev=rev,base=BASE,bag='mildbag',wide=ARMS[tag],
                     train=write(Path(dest),train,op=='create'),
                     audit=write(Path('audit'+dest+'r1'),audit,op=='create')),sort_keys=True,indent=2))
