"""Build a separate checkpoint verifier for the conditional per-slot experiment.

The main verifier and the locked choice remain byte-for-byte unchanged.
Only the per-slot method and its two prespecified seed pairs are recognized
by this standalone verifier. It requires the first-round negative result.
"""
import ast
from hashlib import sha256
from pathlib import Path
import sys

import replica_release

BASE='7fd7d685f53b725da266c13cdc70138cbb1f9cfc4c892b5d23d8cd1cfc6e0500'
NAME='history_release63.py'


def generate():
    raw=Path(replica_release.__file__).read_bytes()
    assert sha256(raw).hexdigest()==BASE
    src=raw.decode()
    def swap(before,after):
        nonlocal src
        assert src.count(before)==1,before
        src=src.replace(before,after)
    swap('Move policy checkpoints privately with the locked method, seed, prefix and smoke-test report.',
         'Conditional exploratory history transfers only. See explore_build.py.')
    swap('from replica_choice import check,CONTROL,family',"""from replica_choice import check,CONTROL,family
from explore_condition import allowed,CHOICE,CANDIDATE,SELECTED,scope


def condition(method,seed,age):
    n=36 if age==54036 else 5000
    scope(method,seed,n)
    seal=os.environ['EXPLORATION63']
    assert allowed(Path('.'),seal,method,seed,n)=='history'
    return seal""")
    swap('    winner=check(choice)\n    assert method in (winner,CONTROL)',
         """    assert check(choice)==SELECTED
    seal=condition(method,seed,age)
    assert method==CANDIDATE and method!=SELECTED""")
    swap('return dict(stem=stem,age=age,method=method,seed=seed,arm=arm,parent=OFFICIAL,bank=BANK,code=TRAIN,',
         """return dict(exploratory=True,condition=seal,stem=stem,age=age,method=method,seed=seed,arm=arm,
                parent=OFFICIAL,bank=BANK,code=TRAIN,""")
    swap("    r['choice']=digest(choice)","    r['choice']=digest(choice)\n    assert r['choice']==CHOICE")
    swap("    return root/'transport50'/'review'/'replicas63'/str(seed)",
         """    scope(name,seed,36 if age==54036 else 5000)
    return root/'transport50'/'review'/'exploration63'/str(seed)""")
    swap("    identify(name,seed,age)\n    if action=='pack':",
         "    identify(name,seed,age)\n    condition(name,seed,age)\n    if action=='pack':")
    ast.parse(src)
    return src.encode()


def build(folder,create):
    path=folder/NAME
    data=generate()
    if create:
        folder.mkdir()
        with path.open('xb') as f:
            f.write(data)
    assert path.read_bytes()==data
    return sha256(data).hexdigest()


if __name__=='__main__':
    assert len(sys.argv)==3 and sys.argv[2] in ('create','check')
    print(build(Path(sys.argv[1]),sys.argv[2]=='create'))
