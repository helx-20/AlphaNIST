"""Identify project files reachable by static imports for matched 53k trials.

This covers local Python sources, branch thresholds and timing calibration.
External packages, checkpoints, the simulator revision and trial settings
have separate checks. The 54k extension has a guarded local import.
"""
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOTS=('train.py','search_trial.py','parallel_start.py','evaluate.py','five_report.py')
EXTRA={'score_split.py':('scoreSweep53.json',),
       'temporal_rank.py':('timingCalibration53.json',)}
# The full package is small. Require a fixed minimum independently of both
# the package directory and the manifest, including the relative .common import.
TERMS={f'five_terms/{n}.py' for n in ('__init__','common','peg12','peg16','rj45','rod8')}
PATH=r'(?:[A-Za-z_0-9]+\.(?:py|json)|five_terms/[A-Za-z_0-9]+\.py)'


def dependencies(available,read,roots=ROOTS):
    names=set(available)
    todo=set(roots)
    seen={}
    while todo:
        key=min(todo)
        todo.remove(key)
        if key in seen:
            continue
        assert key in names and re.fullmatch(PATH,key),key
        content=read(key)
        seen[key]=hashlib.sha256(content).hexdigest()
        if key.endswith('.json'):
            json.loads(content)
            continue
        tree=ast.parse(content,filename=key)
        for node in ast.walk(tree):
            if isinstance(node,ast.Import):
                modules=[x.name for x in node.names]
            elif isinstance(node,ast.ImportFrom):
                modules=[node.module] if node.module else []
            else:
                continue
            for mod in modules:
                if mod.split('.')[0]=='five_terms':
                    todo.update(TERMS)
                    todo.update(k for k in names if k.startswith('five_terms/') and k.endswith('.py'))
                    continue
                path=mod.split('.')[0]+'.py'
                if path=='extension_source.py':
                    guards={'train.py':'trial and trial.offset','search_trial.py':'t.offset',
                            'light_report.py':'offset'}
                    # The 54k-only extension accesses a changing admission ledger.
                    assert any(isinstance(x,ast.If) and node in x.body and
                               ast.dump(x.test)==ast.dump(ast.parse(guards[key],mode='eval').body)
                               for x in ast.walk(tree))
                    continue
                if path in names:
                    todo.add(path)
        todo.update(EXTRA.get(key,()))
    return dict(sorted(seen.items()))


def manifest(repo,rev):
    assert re.fullmatch('[a-f0-9]{7,40}',rev)
    def git(*args):
        return subprocess.check_output(['git','-C',str(repo),*args])
    commit=git('rev-parse','--verify',rev+'^{commit}').decode().strip()
    assert re.fullmatch('[a-f0-9]{40}',commit) and commit.startswith(rev)
    listing=git('ls-tree','-r','--name-only',commit,'official/').decode().splitlines()
    files=[k[len('official/'):] for k in listing]
    return dict(commit=commit,roots=list(ROOTS),
                files=dependencies(files,lambda k:git('show',commit+':official/'+k)))


def verify(src,data):
    assert re.fullmatch('[a-f0-9]{40}',data['commit']) and data['roots']==list(ROOTS)
    entries=data['files']
    assert set(ROOTS)<=set(entries)
    assert all(re.fullmatch(PATH,k) and re.fullmatch('[a-f0-9]{64}',v)
               for k,v in entries.items())
    paths=[p.name for p in src.iterdir() if p.is_file()]
    paths.extend(p.relative_to(src).as_posix() for p in (src/'five_terms').rglob('*.py') if p.is_file())
    fresh=dependencies(paths,lambda k:(src/k).read_bytes())
    if fresh!=entries:
        raise ValueError('Different code: '+', '.join(sorted(
            k for k in set(fresh)|set(entries) if fresh.get(k)!=entries.get(k))))
    return len(entries)


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='list':
        print(json.dumps(manifest(Path(__file__).resolve().parents[1],sys.argv[2]),indent=2))
    else:
        _,cmd,folder,record=sys.argv
        assert cmd=='verify'
        data=json.loads(Path(record).read_bytes())
        print('CODE_OK',data['commit'],verify(Path(folder),data))
