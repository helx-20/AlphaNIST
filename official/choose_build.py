"""Two read-probability interventions in the data source. Keep the 8-step clock and original table."""
from pathlib import Path
import json,sys,re,ast,subprocess
from dense_build import BASE,HERE,BAGS,edit,write,sha
from return_build import files as recovered

ARMS={'readmore':False,'readless':True}
INPUTS=['choose_build.py','choose_index.py','choose_check.py','choose_initial.py','restart_initial.py',
        'return_build.py','dense_build.py','READ_TRAIN_CN.md']


def files(tag,rev):
    assert tag in ARMS and re.fullmatch('[0-9a-f]{40}',rev)
    for f in INPUTS:
        assert (HERE/f).read_bytes()==subprocess.check_output(['git','-C',str(HERE),'show',rev+':official/'+f])
    less=ARMS[tag]
    train,audit=recovered('backmild',rev)
    old,proof=dict(train),dict(audit)
    assert sha(train['starts.json'])==BAGS['mildbag']
    for folder,names in [(train,['choose_index.py','choose_initial.py','restart_initial.py']),
                         (audit,['choose_check.py'])]:
        for f in names:
            assert f not in folder
            folder[f]=(HERE/f).read_bytes()
    edit(train,'search_trial.py',("'Backmild'","'"+tag.capitalize()+"'"))
    edit(train,'commit_guard.py',('recovery.complete(ticks,slots,tree_age,done,fail,out[0])',
          'recovery.complete(ticks,slots,tree_age,done,fail,out[0],done & ~(success & ~fail))'))
    edit(train,'return_state.py',('from return_index import Index,BACK','from choose_index import Index,BACK'),
         ('Index(WIDTH,SIZE,raw.device,target.seed)',f'Index(WIDTH,SIZE,raw.device,target.seed,{less})'),
         ('def complete(self,t,slot,age,done,unsafe,obs):','def complete(self,t,slot,age,done,unsafe,obs,failed):'),
         ('        keep=self.bank.put(t-1,slot,age,unsafe)',
          '        self.bank.finish(slot,done,failed)\n        keep=self.bank.put(t-1,slot,age,unsafe)'),
         ('        self.bank.offset[ids]=off','        self.bank.begin(ids)\n        self.bank.offset[ids]=off'),
         ('rows=log,max_error=', 'rows=log,classes=torch.cat(self.bank.classes).cpu(),max_error='))
    edit(audit,'more_state.py',('Backmild{',tag.capitalize()+'{'))
    edit(audit,'more_transfer.py',("'bag88backmild'","'bag88"+tag+"'"))
    edit(audit,'more_audit.py',("recovery='backmild'",f"recovery='{tag}'"))
    edit(audit,'global_replay.py',('from return_check import Check','from choose_check import Check'),
         ("check=Check(tape['recovery'],d['seed'],WIDTH,tasks,at,labels)",
          f"check=Check(tape['recovery'],d['seed'],WIDTH,tasks,at,labels,{less})"))
    assert {f for f in old if old[f]!=train[f]}=={'search_trial.py','return_state.py','commit_guard.py'}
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
    print(json.dumps(dict(tag=tag,rev=rev,base=BASE,bag='mildbag',less=ARMS[tag],
                     train=write(Path(dest),train,op=='create'),
                     audit=write(Path('audit'+dest+'r1'),audit,op=='create')),sort_keys=True,indent=2))
