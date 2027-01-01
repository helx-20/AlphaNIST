"""Pin the official continuation to 97k, test its complete range and reject malformed parents."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from stride_build import files
from stride_review import files as checks
from summit_build import AGES,BASE,BUDGET,build,content,review,HERE
from summit_source import key,parse


def reject(f,*args):
    try:
        f(*args)
    except AssertionError:
        return
    raise AssertionError(f)


def test():
    raw=(HERE/'strideParent97.json').read_bytes()
    before=files(HERE.parent,raw)
    after=content(raw)
    assert before.keys()==after.keys()
    assert [k for k in before if before[k]!=after[k]]==['span_restore.py']
    assert after['span_restore.py']==before['span_restore.py'].replace(b'4000:4000',b'23000:23000')
    for field in ('lr','age','stem','entropy_off','seeds','model','sim','log','parent'):
        d=json.loads(raw)
        d[field]=None
        reject(content,(json.dumps(d,indent=2)+'\n').encode())
    with TemporaryDirectory() as tmp:
        pin=Path(tmp)/'train'
        folder=Path(tmp)/'review'
        build(pin,folder,True)
        build(pin,folder,False)
        old=checks(pin)
        new=review(pin)
        assert sorted(k for k in old if old[k]!=new[k])==['span_state.py','span_transfer.py']
        sys.path[:0]=[str(folder),str(pin)]
        import span_state as st
        import span_restore as sr
        assert st.AGES==AGES and st.UPDATES==BUDGET and st.BASE==BASE
        assert sr.SEEDS==(86,87) and sr.OPEN=={36:36,23000:23000}
        assert st.spec(97036)==('AdaptiveLongS86U36',36)
        for t in AGES:
            assert parse(key(97,t//1000))==(97,t//1000)
            assert st.spec(t)==('AdaptiveLongS86U23000',23000)
        for i in range(1,23001):
            assert sr.entropy(23000,i)==.006
        for t in (97000,97035,97037,98001,119999,120001,121000):
            reject(st.spec,t)
        for name in ['a101ppo100','a120ppo97','a120ppo121','a120ppo098','a120ppo113x']:
            reject(parse,name)
        (pin/'span_restore.py').write_bytes(before['span_restore.py'])
        reject(build,pin,folder,False)
    print('97k parent; 23 releases; 23000 active entropy updates; all negatives passed')


if __name__=='__main__':
    test()
