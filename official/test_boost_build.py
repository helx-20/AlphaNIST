from pathlib import Path
import sys,json
import numpy as np
from boost_pick import extra
EXPECTED='313c0c69862a2f89123bf53180c625a7d96efdf4d2abece8bec99c8455a36d4b'
LAW='57d45d247d1ef2c127280cf29cebecf822099137d4533fd918a7c6720563bd13'
REASSIGNED=266803
from boost_build import files,CERT,ARMS,HERE,sha,DIGEST
from boost_initial import trials


def check():
    actual=(HERE/'boost105starts.json').read_bytes()
    assert sha(actual)==DIGEST and sha((HERE/'BOOST_DATA_CN.md').read_bytes())==CERT
    d=json.loads(actual)
    plan=json.loads((HERE/'boostChange105.json').read_bytes())
    assert plan['arrays'][3]==EXPECTED and plan['laws'][3]==LAW and plan['moved'][1]==REASSIGNED
    assert plan['ideal']['error_l1']<1e-14
    # Four identical histories, two zeros. Each eligible row gets 10.5 additional copies.
    task=np.repeat(np.arange(5),6)
    data=np.zeros((30,8),np.int64)
    data[:,1]=2
    data[:,2]=np.tile([1,1,1,1,0,0],5)
    data[:,4]=data[:,2]
    for weight in (0,2):
        out,t=extra(task,data,weight)
        np.testing.assert_array_equal(out,np.tile([12,12,11,11,1,1],5))
        np.testing.assert_allclose(t.sum(),1.)
    assert d['array']==EXPECTED and d['table']==LAW and d['certificate']==CERT
    copies=np.array(d['copies'])
    prev=np.array(json.loads((HERE/'dense97deepbag.json').read_bytes())['copies'])
    assert copies.sum()==2097152 and np.abs(copies-prev).sum()==2*REASSIGNED
    assert ARMS=={'boostback':'boostbag'}
    initial=trials(Path.cwd(),'boostback',36)
    assert list(initial)==[80,81] and all(k[2] is None for k in initial.values())
    if len(sys.argv)==2:
        train,audit=files('boostback',sys.argv[1])
        assert train['starts.json']==actual
        assert b"recovery='boostback'" in audit['more_audit.py']
        assert 'return_state.py' in train and 'return_check.py' in audit
    print('sevenfold input table and initial alignment verified',len(sys.argv)==2)


if __name__=='__main__':
    check()
