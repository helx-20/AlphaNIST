"""Unchosen reference lanes, endpoint overlap, multiple births, order and no RNG use."""
import torch
from stream_order import FIRST,END,FULL
from failure_capture import summarize,observe


def rejects(fn):
    try:fn()
    except AssertionError:return
    raise AssertionError('a corrupt observation passed')


def snapshot():
    from refit_head import scores
    from fork_head import representation
    torch.manual_seed(921)
    data={'mu':torch.zeros(294),'sd':torch.ones(294)}
    for k,f,m in [(0,294,256),(2,256,256),(4,256,3)]:
        data[f'layers.{k}.weight']=torch.randn(m,f)/f**.5
        data[f'layers.{k}.bias']=torch.randn(m)
    h=dict(model=data,params=dict(mu=torch.zeros(267),sd=torch.ones(267),
               coef=torch.randn(268,2,dtype=torch.double)*.05,scale=torch.tensor([1.,50.])))
    x,v,t,w=torch.randn(19,294),torch.randn(19),torch.arange(19),torch.rand(19)+.2
    state=torch.random.get_rng_state()
    out={}
    original=scores(h,h,x,v,t,w)
    from failure_capture import observed_scores
    saved=observed_scores(h,h,x,v,t,w,observe=out)
    assert all(torch.equal(u,r) for u,r in zip(original,saved,strict=True))
    assert torch.equal(out['risk81'].double(),representation(data,x,v,t)[:,256:259])
    assert torch.equal(out['value81'],v)
    assert torch.equal(state,torch.random.get_rng_state())


def exercise():
    snapshot()
    torch.manual_seed(487)
    state=torch.random.get_rng_state()
    for offset in (0,1):
        Credit,noise=observe()
        obs=noise('cpu')
        rejects(lambda:noise('cpu'))
        scale=torch.linspace(.1,3.,19,dtype=torch.double)
        book=Credit(torch.arange(FULL),(scale*0.,scale*0.),scale)
        ends=[(FIRST,1,1),(FIRST,2,0),(FIRST+1,1,2),(FIRST+10,7,3),(FIRST+349,8,1)]
        n=len(ends)
        for t in range(FIRST,END):
            ended=torch.zeros(FULL,dtype=torch.bool)
            success=ended.clone()
            unsafe=ended.clone()
            for u,j,bit in ends:
                if u==t:
                    ended[j]=True
                    success[j]=bool(bit&1)
                    unsafe[j]=bool(bit&2)
            success[10]=True
            obs.done(ended,success,unsafe)
        starts=torch.tensor([FIRST,FIRST,FIRST+1,FIRST,FIRST])
        spans=torch.tensor([1,1,1,11,350])
        keys=[int(b)*FULL+j for b,(_,j,_) in zip(starts,ends,strict=True)]
        rejects(lambda:obs.classes(keys,starts,spans+1))
        rejects(lambda:obs.classes(keys,starts+1,spans))
        rejects(lambda:obs.classes([k+100 for k in keys],starts,spans))
        w=torch.tensor([.5,1.,1.25,.25,1.875])
        y=torch.arange(n*len(scale),dtype=torch.float32).view(n,-1)/13.-offset
        mark=torch.tensor([0,2,1,1,0])
        book.carry={k:g.clone() for k,g in zip(keys,y,strict=True)}
        book.bands=torch.empty(0)
        out=torch.cat([book.consume(keys[q],starts[q],spans[q],w[q]) for q in (slice(0,3),slice(3,5))])
        assert torch.equal(y,out) and not book.carry
        extra=book.breakdown()['failure']
        assert torch.equal(extra['ids'],torch.tensor(keys))
        assert torch.equal(extra['code'],mark)
        assert extra['bits'].tolist()==[1,0,2,3,1]
        assert extra['end'].tolist()==[t*FULL+j for t,j,_ in ends]
        torch.testing.assert_close(extra['norm'][:,0],y.double().square().sum(1))
        torch.testing.assert_close(extra['norm'][:,1],(y.double()*scale).square().sum(1))
        z=torch.stack([sum(float(w[i])*y[i].double() for i in range(n) if mark[i]==j) for j in range(3)])
        torch.testing.assert_close(extra['vectors'],z)
        x=y.repeat(3,1)
        u=torch.zeros_like(z)
        d=summarize(x,w.repeat(3),mark.repeat(3),scale,u)
        torch.testing.assert_close(u,3*z)
        torch.testing.assert_close(d,extra['norm'].repeat(3,1))
        rejects(lambda:summarize(x,w.repeat(3),mark.repeat(3)+1,scale,u))
        assert noise('cpu').cursor==FIRST
        assert torch.equal(state,torch.random.get_rng_state())
    print('terminal bits, 350-step boundary, repeat birth, random state, raw and scaled energies and three sums ok')


if __name__=='__main__':
    exercise()
