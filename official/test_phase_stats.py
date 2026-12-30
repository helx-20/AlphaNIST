import numpy as np
from phase_stats import profile,totals


def test():
    rng=np.random.default_rng(1520)
    pairs=0
    for trial in range(80):
        size=trial+1
        n=rng.integers(1,18,size=size)
        x=rng.choice([0.,5.,6.,50.,51.,70.,88.,126.],size=(n.sum(),32)).astype('float32')
        force=rng.random(size)<.5
        x[:,31]=rng.choice([0.,5.,6.,50.],size=len(x))
        x[n.cumsum()[force]-1,31]=51.
        if trial==0:
            x.fill(0.)
            force[:]=False
        p=profile(x,n,x[:,-1].copy(),force)
        p.update(code=force.astype(int),task=np.arange(len(n))%5)
        t=totals(p)['-1']
        assert t['force']['n']==sum(force)
        assert t['success']['phases'][-1]==0
        assert t['all']['phases'][-1]==sum(force)
        assert sum(t['force']['before'])==sum(force)
        for i,y in enumerate(np.split(x,n.cumsum()[:-1])):
            pairs+=1
            assert p['signal'][i]==max(y[:-1,-1],default=0)
            assert p['before'][i]==max(y[:-1].flatten(),default=0)
            assert p['inside'][i]==y[:,:31].max()
            ar=(y>50)
            runs=''.join('1' if h else '0' for h in ar.flat).split('0')
            assert p['run'][i]==max(map(len,runs))
            assert p['ticks'][i]==ar.sum()
            assert p['lead'][i]==max([len(y)-j-1 for j in range(len(y)) if ar[j].any()],default=-1)
            assert np.array_equal(p['phases'][i],ar.any(0))
    x=np.zeros((5,32),np.float32)
    x[0,30:]=51.
    x[1,:4]=51.
    x[1,30]=51.
    x[2,0]=51.
    x[3,15]=50.
    x[4,31]=51.
    n=np.array([1,1,1,2])
    f=np.array([True,False,False,True])
    h=profile(x,n,x[:,31],f)
    assert h['run'].tolist()==[2,4,1,1] and h['ticks'].tolist()==[2,5,1,1]
    for pos,v in [((2,4),np.inf),((0,31),50.),((0,31),100.),((3,10),-1.)]:
        z=x.copy()
        z[pos]=v
        try: profile(z,n,x[:,31],f)
        except AssertionError: pass
        else: raise AssertionError('rejected case passed')
    print(pairs,'variable episodes and four invalid cases passed')


if __name__=='__main__':
    test()
