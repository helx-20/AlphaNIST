"""Check identities through the sealed training directories and reject crossed parent/age combinations."""
import json
from pathlib import Path
import sys
from focus_source import parse,key,device,ARMS,resolve,read,REPO,GATE
from five_banks import BANKS
from focus_live import ranking,LINEAR
from focus_resume import make
from focus_review import revision
from focus_recheck import continue_review
from focus_parent import validate


def rejects(f,*args):
    try:
        f(*args)
    except (ValueError,AssertionError,KeyError):
        return
    raise AssertionError(args)


def test():
    for name in ARMS:
        for k in (72,76):
            for m in range(k+1,k+5):
                label=key(k,name,m)
                assert parse(label)==(k,name,m)
                assert [device(label,b) for b in BANKS]==[0,0,1,0,1]
                rejects(parse,'n'+label[1:])
            for m in (k,k+5,k+20):
                rejects(key,k,name,m)
            rejects(key,k,'warnbase',k+1)
    print('PASS 32 labels, bank order and crossed ages')
    if len(sys.argv)==1:
        return
    assert len(sys.argv)==2
    e=int(sys.argv[1])
    assert e in (76,80)
    for name in ARMS:
        d,p,parent,rev=resolve(e-4,name)
        r=json.loads(p.with_suffix('.json').read_bytes())
        assert r['ranking']==ranking(name)
        if e==76:
            assert r['linear']==(name in LINEAR)
        else:
            assert parent['method']==name
            validate(parent)
            rejects(validate,dict(parent,ranking='wrong'))
        print(name,e,p.name,rev[:10])


if __name__=='__main__':
    test()
