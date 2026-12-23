"""Check the two combinations against their separate margins and delayed raw paths."""
import torch

from online_starts import propose,options
from search_trial import Trial,ONLINE
from risk_bands import groups
from target_reset import probabilities
from test_online_starts import reject,test as simulate


def test():
    torch.set_num_threads(1)
    gen=torch.Generator().manual_seed(246)
    cells=torch.randint(35,(8192,),generator=gen)
    cells[-199:]=4
    task=cells%5
    p,_=probabilities(cells)
    probs=torch.randn(len(cells),3,generator=gen).softmax(1)
    info=dict(groups=groups(cells,probs,'bandtotal'),probabilities=probs)
    assert torch.equal(groups(cells,probs,'lateband'),info['groups'])
    n=torch.randint(1,700,(len(cells),),generator=gen).double()
    t=n*torch.randint(1,351,(len(n),),generator=gen)
    all_failed=(task==4)*n
    filters=all_failed*torch.rand(len(n),generator=gen).double()
    for late,all_bad in ((n*0,n*0),(n*0,all_failed),(filters,all_failed),(filters,n)):
        h=torch.stack((t,n,late,all_bad),1)
        full=propose(cells,h,'latetask')
        assert (full>=p*.25).all()
        within=propose(cells,h[:,:3],'latehazard')
        base=propose(cells,h[:,[0,1,3]],'bytask')
        band=propose(cells,h[:,:3],'lateband',info)
        assert torch.equal(band,propose(cells,h[:,:3],'bandtotal',info))
        for i in range(5):
            pick=task==i
            assert abs(float(full[pick].sum()-base[pick].sum()))<1e-12
            torch.testing.assert_close(full[pick]/full[pick].sum(),5*within[pick],atol=1e-15,rtol=1e-12)
        if not late.any():
            if not all_bad.any():
                first=full.clone()
                fixed=band.clone()
            else:
                assert not torch.allclose(full,first)
                assert torch.equal(band,fixed)
                for i in range(5):
                    k=task==i
                    torch.testing.assert_close(full[k]/full[k].sum(),first[k]/first[k].sum(),
                                               atol=1e-15,rtol=1e-12)
        reject(lambda:propose(cells,torch.stack((t,n,n,n*0),1),'latetask'))
        reject(lambda:propose(cells,h[:,:3],'latetask'))
        reject(lambda:propose(cells,h,'latetask',info))
    assert len(set(ONLINE))==len(ONLINE)
    for m in ('latetask','lateband'):
        assert m in ONLINE and Trial(m,66,1000).arm=='control'
        assert options(m)==(.75 if m=='latetask' else .5,9600)
        c=torch.arange(13,dtype=torch.int32)
        metadata=None if m=='latetask' else dict(groups=groups(c,probs[:13],m),probabilities=probs[:13])
        simulate(method=m,band_info=metadata)
    print('LATE_COMBINATIONS_OK')


if __name__=='__main__':
    test()
