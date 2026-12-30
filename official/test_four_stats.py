"""Check signs against trial-level differences, and source pairing with untouched DR and F."""
import sys
from pathlib import Path
import numpy as np
from four_panel import tables,ARMS,AGES,BANKS,TWO,deep,fast,match,f,boost,cross
from four_stats import compare


def test():
    rng=np.random.default_rng(90)
    slots=rng.integers(0,13,(5,5,50))
    x=rng.integers(0,6,(2,4,*slots.shape))
    for row in x:
        m=tables(row)
        for j,arm in enumerate(ARMS):
            assert m['counts'][arm][0]==(row[j]==0).sum((0,2)).tolist()
    v=compare(x,slots,400)
    assert v['family']==36 and v['seed']==105408
    for key,a in v['items'].items():
        stage,rest=key.split('_',1)
        force=rest.startswith('fewer_force_')
        q=rest.removeprefix('fewer_force_' if force else 'success_')
        y={'mean':x,'at86':x[:1],'at88':x[1:]}[stage]
        d=-np.isin(y,[1,2,3]).astype(int) if force else (y==0).astype(int)
        dr,early,xr,four=d.transpose(1,0,2,3,4)
        if q=='interaction':
            diff=four+dr-early-xr
        else:
            i,j=map(ARMS.index,q.split('_'))
            diff=d[:,i]-d[:,j]
        np.testing.assert_allclose(diff.mean()*100,a['pp'],atol=1e-11)
    # The combination can win both comparisons and still be sub-additive.
    u=rng.random(x.shape)
    x=np.where(u<np.array([.03,.5,.6,.87])[None,:,None,None,None],0,x.clip(min=1))
    r=compare(x,slots,400)
    assert r['beats_both'] and not r['superadditive']
    assert r['items']['mean_success_interaction']['joint'][1]<0
    print('36 signed task comparisons, windows and sub-additive combination passed')


def live(root):
    for age in AGES:
        p=f.report(f'clockPoint{age}.json')
        names=[(mod.key(84,name,age),mod) for mod,name in [(deep,'backdeep'),(fast,'holdfour')]]
        ev={m:mod.source(root,n)[1] for m,(n,mod) in zip(('DR','F'),names,strict=True)}
        for n,mod in names:
            assert [mod.device(n,k) for k in BANKS]==[int(k in TWO) for k in BANKS]
        for arm,mod,n in [('XR',boost,'boostback'),('X4',cross,'boostfour')]:
            ev[arm]=dict(ev['DR'],copies=boost.DIGEST,code=mod.REV,dataset=n,sha=arm,pilot=arm)
        ref=dict(p,training={'DR':ev['DR'],'XR':ev['XR']},ends=list(f.ENDS),codes=['MR','CR','DR','XR'])
        match(age,ev,ref,p)
        for k,v in [('sha',ev['XR']['sha']),('recovery',False),('parent','bad'),('age',84000),('copies','bad'),('code',boost.REV),('first',[])]:
            try:
                match(age,dict(ev,X4=dict(ev['X4'],**{k:v})),ref,p)
            except AssertionError:
                pass
            else:
                raise AssertionError(k)
        print(age,'native DR/F sources, X4 synthetic binding and 7 mismatches passed')


if __name__=='__main__':
    test()
    if len(sys.argv)>1:
        live(Path(sys.argv[1]))
