"""Exercise a mismatch, an earlier failure, and a non-summary failure on temporary records."""
import json
import os
import tempfile
from pathlib import Path
from audit_mismatch import record,digest,mismatch


def check(at,early):
    summary=dict(at=at,threads=8,reference='a',scores='a',q=[2,dict(x=.1)])
    updated=dict(summary=dict(at=at-early,threads=8,q=[2,dict(x=.2)]))
    path=Path('risk.pt')
    path.write_bytes(b'fixed')
    assert False


def test():
    assert list(mismatch({'a':(1,2)},dict(a=(1,2))))==[]
    assert len(list(mismatch([1,2],[0])))==2
    assert list(mismatch({'a':1},{'a':1,'c':0}))[0]['absent']=='computed'
    with tempfile.TemporaryDirectory() as tmp:
        base=Path.cwd()
        try:
            os.chdir(tmp)
            for early in [False,True]:
                try:
                    check(128000,early)
                except AssertionError as e:
                    assert record(e,mismatch,'not_present') is None
                    f=record(e,check,'label')
                    obj=json.loads(Path(f).read_text())
                    assert obj['sha']==digest('risk.pt') and obj['step']==128000
                    assert obj['verifier']==digest(__file__)
                    if early:
                        assert 'changes' not in obj
                    else:
                        assert obj['changes']==[dict(path=['q',1,'x'],computed='0.2',stored='0.1')]
                else:
                    raise ValueError('test must trigger')
            assert len(list(Path('.').glob('*.json')))==2
        finally:
            os.chdir(base)
    print('Diagnostic files are distinct and scoped to the failing cohort')


if __name__=='__main__':
    test()
