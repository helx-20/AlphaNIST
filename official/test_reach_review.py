"""Exercise the audit generator on three isolated snapshots, including swapped logs and clocks."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from reach_build import build as train
from reach_parent import METHODS,phase,duration,preceding
from reach_review import build,TRAIN,OPEN_TRAIN
from test_reach_parent import fake


def test():
    repo=Path(__file__).resolve().parents[1]
    with TemporaryDirectory() as tmp:
        for k in (68,72,76):
            for m in METHODS:
                e=fake(m,k)
                if k>68:
                    e['code']=TRAIN if preceding(m,k)==5000 else OPEN_TRAIN
                n=duration(m,k)
                end=k+n//1000
                base=Path(tmp)/(m+str(k))
                check=Path(tmp)/(m+str(k)+'_verify')
                train(repo,base,json.dumps(e).encode(),True)
                assert build(check,base,True)==build(check,base,False)
                kind='wider' if m=='flatplain' else 'more'
                stamp=phase(k)
                env=dict(os.environ,PYTHONPATH=os.pathsep.join([str(check),str(base)]))
                subprocess.run([sys.executable,str(check/f'test_{kind}_state.py')],cwd=tmp,env=env,check=True)
                command=f"""
from {kind}_state import ident,TRAIN
import {kind}_transfer as transfer
import {kind}_audit
from pathlib import Path
from search_trial import Trial
assert TRAIN=={(TRAIN if n==5000 else OPEN_TRAIN)!r}
for a in range({k+1},{end+1}):
    m={m!r}
    assert transfer.ident(m,a*1000)[0]==Trial(m,{stamp['first']},{n}).stem
    loc=transfer.location(Path('root'),m,a*1000)
    assert loc.parts[-3]=='reach{end}' and str(a*1000)==loc.parts[-2]
"""
                subprocess.run([sys.executable,'-c',command],cwd=tmp,env=env,check=True)
                for n in ('state','audit','transfer'):
                    content=(check/f'{kind}_{n}.py').read_text()
                    assert not re.search(r'\b(64001|64036|11036|11000|1280020|11272323072)\b',content)
                    for line in content.splitlines():
                        if '64000' in line:
                            assert '[64000,128000]' in line,line


if __name__=='__main__':
    test()
