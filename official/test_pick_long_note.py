"""Negative controls for the extended report, independent of the real rollout outcomes."""
from pathlib import Path
import contextlib,io,tempfile
from hashlib import sha256
import json
import numpy as np
import pick_long_note as note
from pick_long_compare import *

def save(path,value):
    data=json.dumps(value,allow_nan=False).encode()
    path.write_bytes(data)
    return sha256(data).hexdigest()


def test(folder):
    g=np.random.default_rng(2717)
    slots=np.tile(np.arange(4096)%1501,(5,5,1))
    slots[0,:,:1502]=np.arange(1502)
    task=g.choice(3,size=(*slots.shape,16),p=[.972,.023,.005])
    task[:,:,:72,:4]=0
    q=analyze(task,slots,5000)
    q['groups']=[list(x) for x in ORDER]
    q['inputs']={}
    totals={}
    for a in AGES:
        name='pickLongPoint'+str(a)+'.json'
        doc=dict(at=a*1000,order=[],training={},totals={},trials=102400,slots=37530)
        for m,code in zip(ARMS,CODES,strict=True):
            i=ORDER.index((code,a))
            n=label(m,a)
            c=np.array(q['counts'])[:,:,i]
            doc['order'].append(n)
            doc['training'][n]=dict(sha=n)
            if m in ARMS[:2] and a in (88,90):
                totals[code,a]=n
            doc['totals'][n]=dict(by_task=c[0].tolist(),safety=c[1].tolist(),timeout=c[2].tolist(),success=int(c[0].sum()))
        q['inputs'][name]=save(folder/name,doc)
    save(folder/'pickLongFull90.json',q)
    note.account=lambda root:([['W','88–90',9,7,'77.78%',.4,.3]],totals)
    f=io.StringIO()
    with contextlib.redirect_stdout(f):
        note.render(folder)
    assert '102,400' in f.getvalue() and '25 项' in f.getvalue()
    for k in q['items']:
        q['items'][k]['pp']+=.0001
        try:
            note.check(folder,q,totals)
        except AssertionError:
            pass
        else:
            raise AssertionError(k)
        q['items'][k]['pp']-=.0001
    for k in totals:
        tmp=totals[k]
        totals[k]=None
        try:
            note.check(folder,q,totals)
        except AssertionError:
            pass
        else:
            raise AssertionError(k)
        totals[k]=tmp
    print('Reconstructed repeated-slot table, 25 wrong terms and 4 wrong training outputs rejected')


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as root:
        test(Path(root))
