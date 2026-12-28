"""Seal three data-only variants and their independent restart audits."""
from pathlib import Path
import json
import re
import subprocess
import sys
from dense_build import BASE,MAIN,AUDIT,HERE,original,edit,write,files as expanded

ARMS={'backplain':'plain','backmild':'mildbag','backdeep':'deepbag'}


def files(tag,rev):
    assert tag in ARMS and re.fullmatch('[0-9a-f]{40}',rev)
    for f in ('return_build.py','return_index.py','return_state.py','return_check.py','dense_build.py'):
        assert subprocess.check_output(['git','-C',str(HERE),'show',rev+':official/'+f])==(HERE/f).read_bytes()
    base=ARMS[tag]
    src,proof=(original(MAIN),original(AUDIT)) if base=='plain' else expanded(base,rev)
    family='Search' if base=='plain' else base.capitalize()
    transport='reach88' if base=='plain' else 'bag88'+base
    original_train='ca85061c5b88f49a4369e77dfc3857e8aa1e7bdf' if base=='plain' else rev
    before=dict(src)
    for f in ('return_index.py','return_state.py'):
        src[f]=(HERE/f).read_bytes()
    proof['return_check.py']=(HERE/'return_check.py').read_bytes()
    edit(src,'search_trial.py',(f"family='Extend' if self.offset else '{family}'",
                                f"family='Extend' if self.offset else '{tag.capitalize()}'"))
    edit(src,'commit_guard.py',('    unwrapped_act=alg.act',"""    from return_state import Recovery
    recovery=Recovery(target)
    unwrapped_act=alg.act"""),
         ('        feedback.observe(ticks,obs,raw.episode_length_buf,cover.root)',
          '        recovery.remember(ticks,obs)\n        feedback.observe(ticks,obs,recovery.age(),cover.root)'),
         ('            tree_age=raw.episode_length_buf.clone()','            tree_age=recovery.age()'),
         ('                                   w,lineage,done,done & ~(success & ~fail),fail)',
          """                                   w,lineage,done,done & ~(success & ~fail),fail,recovery.bank.offset)
                    recovery.complete(ticks,slots,tree_age,done,fail,out[0])"""),
         ('    def guarded_update():','    def guarded_update():\n        recovery.verify_dones(alg.storage)'),
         ('        feedback.finish()','        feedback.finish()\n        target.recovery=recovery.end(ticks)'))
    edit(src,'pool_runtime.py',('trace=self.trace.cpu(),**extra','trace=self.trace.cpu(),recovery=self.recovery,**extra'))
    edit(src,'flow_paths.py',("'task','lineage_units')","'task','lineage_units','prior_clock')"),
         ('lineage,done,failure,unsafe):','lineage,done,failure,unsafe,prior):'),
         ('(12*lineage[ids]).round().long()),1)','(12*lineage[ids]).round().long(),prior[ids]),1)'),
         ('m.shape[1]==9','m.shape[1]==10'),
         ('task,units=m.long().T','task,units,prior=m.long().T'),
         ('    assert ((label>=0)&(label<=2)).all() and (length[label==2]==CAP).all()',
          """    assert ((prior>=0)&(prior<=CAP-8)&(prior+length<=CAP)).all()
    assert ((label>=0)&(label<=2)).all() and ((prior+length)[label==2]==CAP).all()"""))
    assert {f for f in before if before[f]!=src[f]}=={'search_trial.py','commit_guard.py','pool_runtime.py','flow_paths.py'}
    edit(proof,'more_state.py',(f"TRAIN='{original_train}'",f"TRAIN='{rev}'"),
         ("f'"+family+"{name.capitalize()}","f'"+tag.capitalize()+"{name.capitalize()}"))
    edit(proof,'more_transfer.py',("'"+transport+"'","'bag88"+tag+"'"))
    edit(proof,'more_audit.py',("model=entry['model'],risk=entry['risk']",f"recovery='{tag}',model=entry['model'],risk=entry['risk']"))
    edit(proof,'flow_proof.py',('def compare(self,t,done,bad,sf,root,slot,units,task,z):',
                               'def compare(self,t,done,bad,sf,root,slot,units,task,z,prior):'),
         ('task[lane],units[lane]),1)','task[lane],units[lane],prior[lane]),1)'),
         ('[:,[0,1,2,3,5,6,7,8]]','[:,[0,1,2,3,5,6,7,8,9]]'))
    edit(proof,'global_replay.py',('    trace=tape[',"""    from return_check import Check
    assert not tree and series is not None
    check=Check(tape['recovery'],d['seed'],WIDTH,tasks,at,labels)
    check.ticks=steps
    trace=tape["""),
         ('        assert age.min()>=0 and age.max()<350',
          '        assert age.min()>=0 and age.max()<350\n        check.before(t,ix,lane,slot,age)'),
         ('assert terminal[bad].all() and (age[bad[~sf]]==349).all()',
          'assert terminal[bad].all() and (age[bad[~sf]]+check.offset[bad[~sf]]==349).all()'),
         ('            match.compare(t,done,bad,sf,root,slot,units,task,z)',
          """            match.compare(t,done,bad,sf,root,slot,units,task,z,check.offset)
        check.close(t,slice(cut[t+1],cut[t+2]),slot,age,bad,sf)"""),
         ('return dict(steps=int(steps*WIDTH),','return dict(recovery=check.report(),steps=int(steps*WIDTH),'))
    return src,proof


if __name__=='__main__':
    tag,rev,op=sys.argv[1:]
    assert op in ('create','check')
    train,audit=files(tag,rev)
    dest='bag88'+tag+'v1'
    print(json.dumps(dict(tag=tag,rev=rev,base=BASE,bag=ARMS[tag],
                     train=write(Path(dest),train,op=='create'),
                     audit=write(Path('audit'+dest+'r1'),audit,op=='create')),sort_keys=True,indent=2))
