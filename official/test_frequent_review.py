"""Exercise generated runtime and permit only the four-update, no-split trial."""
from pathlib import Path
import os
import subprocess
import sys
from tempfile import TemporaryDirectory

from frequent_build import build
from frequent_review import create,TRAIN


def test():
    src=Path(__file__).resolve().parent
    with TemporaryDirectory() as tmp:
        p=Path(tmp)
        run,audit=p/'runner',p/'audit'
        build(src.parent,run,True)
        proof=create(src,audit,True)
        assert proof==create(src,audit,False)
        env=dict(os.environ,PYTHONPATH=os.pathsep.join((str(audit),str(run))))
        subprocess.run([sys.executable,'test_frequent_state.py'],cwd=audit,env=env,check=True)
        code="""from pathlib import Path
import frequent_audit as a
import frequent_state as s
import frequent_transfer as t
assert s.TRAIN==%r
for age in s.AGES:
    tag,n,arm=s.ident('growplain',age)
    assert tag==a.Trial('growplain',70,n).stem=='SearchFrequentplainS70U5000' and n==5000 and arm=='control'
    f=t.location(Path('.'),'growplain',age)
    assert f.parent.parent.name=='freq68'
assert s.ident('growplain',64072)==('SearchFrequentplainS70U72',72,'control')
""" % TRAIN
        subprocess.run([sys.executable,'-c',code],cwd=audit,env=env,check=True)
        f=audit/'frequent_state.py'
        f.write_bytes(f.read_bytes().replace(b'cutover=64',b'cutover=48'))
        try:
            create(src,audit,False)
        except AssertionError:
            return
        raise AssertionError('changed cutoff accepted')


if __name__=='__main__':
    test()
    print('Separate run folder, transfer keys, pilot and control checks passed')
