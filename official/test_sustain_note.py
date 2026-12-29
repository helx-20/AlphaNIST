from io import StringIO
from contextlib import redirect_stdout
import numpy as np
from sustain_stats import analyze,order
from sustain_note import render,table,BANDS


def test():
    rng=np.random.default_rng(17)
    for cool in (False,):
        slots=np.broadcast_to(np.repeat(np.arange(16),256),(5,5,4096))
        y=(rng.random((*slots.shape,len(order())))>.99).astype(int)
        d=analyze(y,slots,100)
        out=StringIO()
        with redirect_stdout(out):
            render(d)
        rows=out.getvalue().splitlines()
        assert sum(r.startswith('| ') for r in rows)==26
        assert all(r.count('|') in (6,9) for r in rows if r.startswith('|'))
        assert not any('None' in r or 'nan' in r for r in rows)
        print('20 contrasts and five training arms verified')


def exercise():
    for m,b in [('T8',8),('T24',24)]:
        x=np.zeros((5,5,2),int)
        d=np.zeros_like(x)
        f=np.zeros((*x.shape,2),int)
        x[0,0,0]=524288000-10
        x[3,0,1]=10
        d[3,0,:]=[1,1]
        f[3,0,1,0]=1
        prev=np.zeros((3,5,5),int)
        prev[0,0,0]=x[0,0,0]
        prev[2,0]=[10,1,0,1,0]
        starts=np.zeros((4,5),int)
        starts[:,0]=[4096,0,1,1]
        q=dict(steps=x.tolist(),drawn=d.tolist(),fail=f.tolist(),bands=BANDS,lead=b)
        a=dict(steps=524288000,recovery=dict(late=q,played=1,per_group=prev.tolist(),starts=starts.tolist()))
        r=dict(age=88000,updates=4000,total=dict(steps=1048576000),ranks=[dict(seed=j,**a) for j in (80,81)])
        for v,w in zip(table(r,m),(x,d,f),strict=True):
            np.testing.assert_array_equal(v,2*w.sum(1))
        r.update(age=92000,ranks=[dict(seed=j,**a) for j in (82,83)])
        table(r,m)
        for attr in ['steps','drawn','fail','lead','bands']:
            u=q[attr]
            q[attr]=0 if attr in ('lead','bands') else np.zeros_like(u).tolist()
            try:
                table(r,m)
            except AssertionError:
                q[attr]=u
                continue
            raise AssertionError((m,attr))
    print('Age and task metrics verified')


if __name__=='__main__':
    test()
    exercise()
