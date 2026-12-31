"""CPU accounting test. Take two already audited solver pairs as synthetic arms. No sorted result is used."""
import contextlib,hashlib,io,json,tempfile
from pathlib import Path
import numpy as np
from rank_note import report
from solve_outcomes import summaries,compare
from solve_review import value


def expand(row):
    # Construct one list consistent with the table. This does not recover a pairing.
    c=np.array(row['table'],int)
    a=np.repeat(np.arange(25),c.ravel())
    return np.stack([a//5,a%5],1).reshape(1,5,1024,2)


def test_note():
    src=Path(__file__).resolve().parent/'solve120pilot.json'
    z=json.loads(src.read_bytes())['panels']
    x,y=expand(z['d']),expand(z['s'])
    u,net=compare(y,x)
    f=(x[...,0]==0)^(x[...,1]==0)
    g=(y[...,0]==0)^(y[...,1]==0)
    flip=dict(old=f.sum(),new=g.sum(),both=(f&g).sum(),fixed=(f&~g).sum(),added=(g&~f).sum(),delta=g.sum()-f.sum())
    assert flip['delta']==u[...,3].sum()
    a=dict(n=3,moved=2,same_key=1,columns=list(range(10)))
    records={k:dict(seconds=1.,log=k,audits=[a,a]) for k in ['d1','d2','r1','r2']}
    panel={k:{**{t:r for t,r in z[j].items() if t not in ('initial_obs_change','first_change','earlier_same','tasks')},
              'summary':summaries(b)} for k,j,b in [('d','d',x),('r','s',y)]}
    v=dict(base=hashlib.sha256(src.read_bytes()).hexdigest(),phase='pilot',gpu=1,net=net,effect={'flip':flip},
           records=records,panels=panel)
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder)
        (root/src.name).write_bytes(src.read_bytes())
        f=root/'rank120pilot.json'
        f.write_text(json.dumps(value(v)))
        buf=io.StringIO()
        with contextlib.redirect_stdout(buf):
            report(root)
        assert '5,120' in buf.getvalue() and len(buf.getvalue().split('|排序后'))==3
        v['net']['rescued']+=1
        f.write_text(json.dumps(value(v)))
        try:
            report(root)
        except AssertionError:
            return
        raise AssertionError('accepted invalid outcome counts')


if __name__=='__main__':
    test_note()
    print('Synthetic pairing arithmetic checked')
