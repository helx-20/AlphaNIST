import torch
from types import SimpleNamespace
from fresh_split import allocate,check_fresh,check_reward,rank_failure
from light_split import transfer


def test_pick():
    torch.manual_seed(42)
    for free in (0,1,2,7,18,35,39,40,63,250,310,320):
        age=torch.ones(320,dtype=torch.long)
        age[:free]=0
        w=torch.ones_like(age,dtype=torch.float32)
        w[free+3:free+47]=.5
        s=rank_failure(torch.randn(320,3).softmax(1),torch.rand(320)*2.)
        def draw(kind,s):
            return allocate(kind,age,w,s,torch.Generator().manual_seed(873))
        ref,a=draw('roulette',s)
        new,b=draw('fresh',s)
        assert a==b and b[-1]==min(20,free//2,int(((w==1)&(age>0)).sum())//5)
        assert torch.equal(new.src,ref.src) and (age[new.src]>0).all() and (w[new.src]==1).all()
        assert (age[new.dst]==0).all() and len(new.dst.unique())==len(new.src)
        assert (age[ref.dst]!=0).all() and ref.keep.shape==(len(new.src),3)
        assert len(torch.cat((ref.src,ref.dst,ref.keep.flatten())).unique())==5*len(ref.src)
        s[age==0]=1.e12
        other,_=draw('fresh',s)
        assert torch.equal(other.dst,new.dst) and torch.equal(other.src,new.src)
        init=w.clone()
        transfer(init,age.clone(),new)
        assert init.sum()==w.sum()-len(new.src)
        assert (init[new.src]==.5).all() and (init[new.dst]==.5).all()
        init=w.clone()
        transfer(init,age.clone(),ref)
        torch.testing.assert_close(init.sum(),w.sum())
    # The source rule and its tie-break must also ignore already occupied lanes.
    age=torch.cat((torch.zeros(40),torch.ones(200)))
    w=torch.ones_like(age)
    w[40:60]=4./3
    w[62:70]=.5
    p,_=allocate('fresh',age,w,torch.ones_like(w),torch.Generator().manual_seed(22))
    assert p.src.tolist()==[60,61]+list(range(70,88))


def test_bootstrap():
    st=SimpleNamespace(rewards=torch.randn(32,16,1),dones=torch.zeros(32,16,1),step=0)
    dst=torch.tensor([3,8,13])
    check_reward(st,dst,0,check_fresh(st,dst,0))
    st.step=8
    st.dones[7,dst]=1
    v=check_fresh(st,dst,8)
    check_reward(st,dst,8,v)
    st.rewards[7,dst]+=1.
    try:
        check_reward(st,dst,8,v)
    except RuntimeError:
        pass
    else:
        raise AssertionError('missed a spurious bootstrap')
    st.dones[7,8]=0
    try:
        check_fresh(st,dst,8)
    except RuntimeError:
        pass
    else:
        raise AssertionError('accepted a live lane')


if __name__=='__main__':
    test_pick()
    test_bootstrap()
    print('reset reuse: counts, rank, resets, transfer and no-bootstrap checks ok')
