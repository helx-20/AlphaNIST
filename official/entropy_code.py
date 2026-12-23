"""Build an isolated copy of the restart code available at the zero-entropy launch.

Only the ordinary trial starting at 54k is changed. The unmodified copy is
used to reproduce historical audits. No source files in either simulator
tree are edited in place.
"""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile


REV='cf2041b989d1c03e4a3beece927a053141f930f0'
CONFIG='34f598d6634620d4ae4a8f0a0d331dc71d986aafbf2e20c290678ebc174f154c'
LOCK='3ca25cb167822a512ee925a7e86708a31da82e101787ab26549780c2e63bb047'
OLD={36:'e173953a72177025efb0f008f628e7c0e7898229b5188906f3c8375789e353e7',
     5000:'166e82fbb9eb38e73d7512c4b188456729248c36e65070bff4574b52ce6ce999'}
VERSIONS=('zero','bonus')


def stamp(blob):
    return sha256(blob).hexdigest()


def treatment(blob):
    assert stamp(blob)==CONFIG
    code=blob.decode()
    changed='self.offset==1000 and self.name=="ordinary"'
    for method,line in (('entropy','return .006'),('stem','return f"EntropyOrdinaryS{self.first}U{self.updates}"'),
                        ('control','return self')):
        prefix=f'    def {method}(self):\n'
        assert code.count(prefix)==1
        code=code.replace(prefix,prefix+f'        if {changed}:\n            {line}\n')
    compile(code,'search_trial.py','exec')
    return code.encode()


def snapshot(repo):
    def git(*args):
        return subprocess.check_output(['git','-C',str(repo),*args])
    files=git('ls-tree','-r','--name-only',REV,'--','official').decode().splitlines()
    paths=[p for p in files if p.endswith('.py')]
    assert len(paths)==251 and len(set(paths))==251
    with ZipFile(BytesIO(git('archive','--format=zip',REV,'--',*paths))) as archive:
        return {str(Path(p).relative_to('official')):archive.read(p) for p in paths}


def build(folder,create=False):
    source=snapshot(Path(__file__).resolve().parents[1])
    updated={**source,'search_trial.py':treatment(source['search_trial.py'])}
    assert [k for k in source if source[k]!=updated[k]]==['search_trial.py']
    if create:
        folder.mkdir(exist_ok=False)
    proof={}
    for name,files in zip(VERSIONS,(source,updated),strict=True):
        dest=folder/name
        manifest={}
        for key,data in files.items():
            path=dest/key
            assert path.resolve().is_relative_to(dest.resolve())
            if create:
                path.parent.mkdir(exist_ok=True,parents=True)
                with path.open('xb') as stream:
                    stream.write(data)
            assert path.read_bytes()==data and not path.is_symlink()
            manifest[key]=stamp(data)
        assert set(manifest)=={str(p.relative_to(dest)) for p in dest.rglob('*.py')}
        proof[name]=dict(files=len(manifest),tree=stamp(json.dumps(manifest,sort_keys=True).encode()),
                         trial=manifest['search_trial.py'],train=manifest['train.py'],
                         ppo=manifest['weighted_ppo.py'],reset=manifest['target_training.py'])
    assert proof['zero']['tree']!=proof['bonus']['tree']
    return dict(commit=REV,changed=['search_trial.py'],**proof)


if __name__=='__main__':
    _,folder,action=sys.argv
    assert action in ('build','check')
    print(json.dumps(build(Path(folder),action=='build'),indent=2))
