"""Build a separate pair of global-reset arms without changing the frozen search runs."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from rolling_build import BASE,insert,replace

EXTRA=('pool_catalog.py','pool_check.py','pool_clone.py','pool_draw.py','pool_probe.py',
       'pool_runtime.py','pool_split.py','pool_schedule.py')
PATCH=('commit_guard.py','five.py','light_split.py','search_trial.py','train.py')


def adapt(name,src):
    if name=='search_trial.py':
        src=replace(src,"START='95cc37b7206a80ddf1cd6890c95b71652fabf048fad1bb41a540fafec4fad0fd'",
                    "from five_banks import OFFICIAL as START")
        src=replace(src,'runner.current_learning_iteration==53001+t.offset',
                    'runner.current_learning_iteration==54001 and t.offset==0')
        src=replace(src,"METHODS=('ordinary'", "METHODS=('poolplain','pooltree','ordinary'")
        src=insert(src,'        assert self.name in METHODS',
                   """        if self.name in ('poolplain','pooltree'):
            assert not self.offset and self.first==66 and self.updates in (36,5000)
            return""")
        src=replace(src,"if self.name in ('reference','repeat') else 0.",
                    "if self.name in ('reference','repeat','poolplain','pooltree') else 0.")
        src=replace(src,"if self.name in ('ordinary','reference',*ONLINE)",
                    "if self.name in ('ordinary','reference','poolplain',*ONLINE)")
        src=insert(src,'    def control(self):',
                   "        if self.name in ('poolplain','pooltree'):\n            return Trial('poolplain',self.first,self.updates)")
        src=insert(src,'    def prepare(self,root):',
                   """        if self.name in ('poolplain','pooltree'):
            assert not Path(self.stem+'.log').exists()
            self.folder(root).mkdir(exist_ok=False)
            return self.folder(root)""")
        src=insert(src,'    def check(self,root):',
                   """        if self.name in ('poolplain','pooltree'):
            from pool_catalog import check
            from pool_runtime import BANK
            check(root.parent,BANK)
            assert self.folder(root).is_dir() and not list(self.folder(root).iterdir())
            return""")
        src=replace(src,"if t.name in ('mean',*SCORED,*TUNED):",
                    "if t.name in ('mean','pooltree',*SCORED,*TUNED):")
    if name=='five.py':
        src=insert(src,'                self._variant_context_name = key',
                   """            import os
            if os.getenv('NIST_SEARCH') in ('poolplain','pooltree'):
                from pool_runtime import install_bank
                install_bank(self,env)""")
    if name=='train.py':
        src=insert(src,'        restore(self, checkpoint, factor)',
                   """        if light:
            from pool_schedule import initialize
            initialize(self,checkpoint,trial)""")
        src=replace(src,'from risk_start import enable','from pool_runtime import enable')
    if name=='light_split.py':
        src=replace(src,'(task[s,None]==task[group])&(score[s,None]>=score[group])',
                    '(score[s,None]>=score[group])')
    if name=='commit_guard.py':
        src=replace(src,'        result = update()',
                    """        from pool_schedule import before_update,after_update
        before_update(alg,diagnostics.trial,ticks)
        result = update()
        after_update(alg,diagnostics.trial,ticks,diagnostics.seed,target,cover)""")
        src=replace(src,'            assert torch.equal(target.draw.ratio,torch.ones_like(target.draw.ratio))',
                    """            from pool_runtime import PoolTarget
            assert isinstance(target,PoolTarget) and not joint and not scored
            assert diagnostics.trial.name in ('poolplain','pooltree')""")
        src=replace(src,'online.max_weight if online is not None else (2.25 if joint else 2.)',
                    'online.max_weight if online is not None else 2.8')
        src=replace(src,'from clone_state import Clone','from pool_clone import MixedClone as Clone')
        src=replace(src,'from light_split import plan as light_plan,transfer as tree_transfer,LightAudit,schedule,banner',
                    'from pool_split import plan as light_plan\n                from light_split import transfer as tree_transfer,LightAudit,schedule,banner')
        src=replace(src,'name=diagnostics.trial.name if diagnostics is not None else None',
                    "assert diagnostics.trial.name=='pooltree'\n                name='softtime'")
        src=insert(src,'                        audit.inspect(p)',
                   '                        target.tickets.record(ticks,scores,p)')
        src=replace(src,'w = lineage*target.draw.ratio[slots] if joint else lineage',
                    'w = lineage*target.draw.ratio[slots]')
        src=insert(src,'            tree_age=raw.episode_length_buf.clone()',
                   '            target.before(ticks,slots,lineage,w,cover.root,tree_age)')
    ast.parse(src)
    return src


def files(repo):
    def git(*args):
        return subprocess.check_output(['git','-C',str(repo),*args])
    keys=git('ls-tree','-r','--name-only',BASE+':official').decode().splitlines()
    paths=[k for k in keys if k.endswith('.py') or k in ('scoreSweep53.json','timingCalibration53.json')]
    assert all(len(Path(p).parts)==1 or Path(p).parts[0]=='five_terms' for p in paths)
    # Read all frozen sources in one git process.
    query=''.join(BASE+':official/'+p+'\n' for p in paths)
    data=subprocess.check_output(['git','-C',str(repo),'cat-file','--batch'],input=query.encode())
    offset=0
    out={}
    changed=[]
    for p in paths:
        end=data.index(b'\n',offset)
        _,kind,length=data[offset:end].split()
        assert kind==b'blob'
        content=data[end+1:end+1+int(length)]
        offset=end+2+int(length)
        if p in PATCH:
            fresh=adapt(p,content.decode()).encode()
            assert fresh!=content
            changed.append(p)
            content=fresh
        out[p]=content
    assert tuple(sorted(changed))==PATCH and offset==len(data)
    for p in EXTRA:
        assert p not in out
        out[p]=(repo/'official'/p).read_bytes()
        ast.parse(out[p])
    return out


def build(repo,dest,create):
    data=files(repo)
    if create:
        dest.mkdir(exist_ok=False)
        (dest/'five_terms').mkdir()
        for p,b in data.items():
            with (dest/p).open('xb') as f:
                f.write(b)
    actual={p.relative_to(dest).as_posix():p.read_bytes() for p in dest.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts}
    assert actual==data
    sha={k:hashlib.sha256(b).hexdigest() for k,b in sorted(data.items())}
    return dict(base=BASE,sha=sha)


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in ('create','check')
    repo=Path(__file__).resolve().parents[1]
    print(json.dumps(build(repo,Path(sys.argv[1]),sys.argv[2]=='create'),indent=2))
