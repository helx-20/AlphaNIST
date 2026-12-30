"""Check signs against trial-level differences, and check DR, F and A against their signed data."""
import sys
from pathlib import Path
import numpy as np
from flex_panel import tables,ARMS,AGES,BANKS,TWO,fast,match,f,flex
from four_panel import boost,cross,deep
from flex_stats import compare


def test():
    rng=np.random.default_rng(90)
    slots=rng.integers(0,13,(5,5,50))
    x=rng.integers(0,6,(2,6,*slots.shape))
    for row in x:
        m=tables(row)
        for j,arm in enumerate(ARMS):
            assert m['counts'][arm][0]==(row[j]==0).sum((0,2)).tolist()
    v=compare(x,slots,400)
    assert v['family']==72 and v['seed']==105624
    for key,a in v['items'].items():
        stage,rest=key.split('_',1)
        force=rest.startswith('fewer_force_')
        q=rest.removeprefix('fewer_force_' if force else 'success_')
        y={'mean':x,'at86':x[:1],'at88':x[1:]}[stage]
        d=-np.isin(y,[1,2,3]).astype(int) if force else (y==0).astype(int)
        dr,early,xr,four,adaptive,xa=d.transpose(1,0,2,3,4)
        if q=='adapt':
            diff=xa+early-adaptive-four
        elif q=='both':
            diff=xa+dr-adaptive-xr
        elif q=='early':
            diff=four+dr-early-xr
        else:
            i,j=map(ARMS.index,q.split('_'))
            diff=d[:,i]-d[:,j]
        np.testing.assert_allclose(diff.mean()*100,a['pp'],atol=1e-11)
    for p in ([.05,.12,.15,.22,.29,.75],[.05,.12,.15,.81,.29,.75]):
        y=np.where(rng.random(x.shape)<np.array(p)[None,:,None,None,None],0,x.clip(min=1))
        r=compare(y,slots,400)
        assert r['beats_three']==(p[3]<p[5])
    print('72 signed contrasts and three-way decision passed')


def live(root):
    for age in AGES:
        p=f.report(f'clockPoint{age}.json')
        names=[(mod.key(84,name,age),mod) for mod,name in [(deep,'backdeep'),(fast,'holdfour'),(fast,'stepwise')]]
        u={m:mod.source(root,n)[1] for m,(n,mod) in zip(('DR','F','A'),names,strict=True)}
        for n,mod in names:
            assert [mod.device(n,k) for k in BANKS]==[int(k in TWO) for k in BANKS]
            assert p['training'][n]==mod.source(root,n)[1]
        for arm,mod,n in [('XR',boost,'boostback'),('X4',cross,'boostfour'),('XA',flex,'boostflex')]:
            u[arm]=dict(u['DR'],copies=flex.DIGEST,code=mod.REV,dataset=n,sha=arm,pilot=arm)
        ev={m:u[m] for m in ARMS}
        ref=dict(p,training={m:u[m] for m in ARMS[:4]},codes=ARMS[:4])
        match(age,ev,ref,p)
        for k,v in [('sha',ev['XR']['sha']),('pilot',ev['X4']['pilot']),('recovery',False),('parent','bad'),
                    ('age',84000),('copies','bad'),('code',boost.REV),('first',[]),('dataset','boostfour'),('entropy_off',1)]:
            try:
                match(age,dict(ev,XA=dict(ev['XA'],**{k:v})),ref,p)
            except AssertionError:
                pass
            else:
                raise AssertionError(k)
        print(age,'native DR/F/A sources, synthetic XA binding, ten mismatches OK')


if __name__=='__main__':
    test()
    if len(sys.argv)>1:
        live(Path(sys.argv[1]))
