from pathlib import Path
import sys,json
import numpy as np
from touch_pick import EXPECTED,LAW,REASSIGNED
from touch_build import files,CERT,ARMS,HERE,sha,DIGEST
from touch_initial import trials


def check():
    actual=(HERE/'touch105starts.json').read_bytes()
    assert sha(actual)==DIGEST and sha((HERE/'TOUCH_DATA_CN.md').read_bytes())==CERT
    d=json.loads(actual)
    plan=json.loads((HERE/'forceForward105.json').read_bytes())['tables']['two_five']
    assert plan==dict(copies=EXPECTED,table=LAW,moved=REASSIGNED)
    assert d['array']==EXPECTED and d['table']==LAW and d['certificate']==CERT
    copies=np.array(d['copies'])
    prev=np.array(json.loads((HERE/'dense97mildbag.json').read_bytes())['copies'])
    assert copies.sum()==524288 and np.abs(copies-prev).sum()==2*REASSIGNED
    assert ARMS=={'touchback':'touchbag'}
    initial=trials(Path.cwd(),'touchback',36)
    assert list(initial)==[80,81] and all(k[2] is None for k in initial.values())
    if len(sys.argv)==2:
        train,audit=files('touchback',sys.argv[1])
        assert train['starts.json']==actual
        assert b"recovery='touchback'" in audit['more_audit.py']
        assert 'return_state.py' in train and 'return_check.py' in audit
    print('two-five input table and initial alignment verified',len(sys.argv)==2)


if __name__=='__main__':
    check()
