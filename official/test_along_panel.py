"""Independent checks of denominators, synthetic paired changes and the two data clocks."""
from along_panel import *


def test():
    rng=np.random.default_rng(1476)
    for kind in ('equal','price'):
        pairs=plan(kind)
        assert len(design(kind))==(8 if kind=='equal' else 10)
        for i,(x,y) in enumerate(pairs):
            a,b=int(x[-2:]),int(y[-2:])
            assert (a-72)*2==b-72 if kind=='equal' else a==b==76+i
            assert report(x).stem.endswith(str(a))
            assert report(y).stem.endswith(str(b))
        slots=rng.integers(0,20,(5,5,48))
        panel={}
        for row in pairs:
            for n in row:
                k=rng.choice(3,size=slots.shape,p=[.8,.15,.05])
                panel[n]=dict(clean=k==0,safety=k==1,timeout=k==2,by100=(k==0)&(rng.random(slots.shape)<.5))
        def rate(n):return panel[n]['clean'].mean()*100
        rates=np.array([rate(x)-rate(y) for x,y in pairs])
        d=metrics(panel,slots,kind,500)
        expect={x:r for (x,_),r in zip(pairs,rates,strict=True)}
        if kind=='equal':
            expect.update(mean=rates.mean(),before=rates[:2].mean(),after=rates[2:].mean(),
                          shift=rates[2:].mean()-rates[:2].mean())
        else:
            expect.update(mean=rates[1:].mean(),slope=np.polyfit(np.arange(76,81),rates,1)[0],
                          shift=rates[-1]-rates[0],fork_change=rate(pairs[-1][0])-rate(pairs[0][0]),
                          control_change=rate(pairs[-1][1])-rate(pairs[0][1]))
        assert set(expect)==set(d['stats'])
        for k,v in expect.items():
            rec=d['stats'][k]
            assert abs(v-rec['pp'])<1.e-10 and rec['joint'][0]<v<rec['joint'][1]
            assert abs(np.diff(rec['joint'])[0]/2-d['multiplier']*rec['se'])<1.e-10
        assert d==metrics(panel,slots,kind,500)
    print('Aligned steps, restart and original clocks, means, end changes and five-point OLS passed')


if __name__=='__main__':
    test()
