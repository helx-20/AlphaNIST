"""Per-step nested edges, arbitrary fan and true terminals at a rollover."""
import torch
from score_returns import ScoreReturns
from test_fork_returns import learner,fork


def run():
    alg=learner(41)
    st=alg.storage
    r=ScoreReturns(alg)
    # Successive steps, fan 3 nested inside fan 5. Include every fan 2..8.
    parents=list(range(7))
    fans=list(range(2,9))
    fork(r,1,parents,fans,list(range(7,35)))
    fork(r,2,[3],[3],[35,36])
    st.rewards[0,7:35,0]=77.
    st.rewards[1,35:37,0]=51.
    st.rewards[31,:,0]=torch.arange(41).float()
    r.compute(torch.zeros(41,1))
    i=7
    for j,f in enumerate(fans):
        first=(j+35+36)/3 if j==3 else j
        answer=(first+sum(range(i,i+f-1)))/f
        assert abs(float(st.returns[0,j,0])-answer)<1e-5
        assert abs(float(st.returns[1,j,0])-first)<1e-5
        assert st.returns[2,j,0]==j
        i+=f-1
    assert (st.returns[0,7:35,0]==77.).all() and (st.returns[1,35:37,0]==51.).all()
    assert r.summary(1)[:2]==[8,30]
    st.step=0
    last=st.returns[-1].clone()
    r.record(32,None)
    assert not r.edges and torch.equal(st.returns[-1],last)
    # A nonterminal destination is an error, even when values happen to agree.
    for fault in ('live','value'):
        alg=learner()
        st=alg.storage
        r=ScoreReturns(alg)
        fork(r,31,[0],[7],list(range(1,7)))
        if fault=='live':
            st.dones[30,4]=False
        else:
            st.values[31,4]=10.
        try:
            r.compute(torch.zeros(12,1))
        except RuntimeError as exc:
            assert ('live lane' if fault=='live' else 'starting values') in str(exc)
        else:
            raise AssertionError(fault)
    print('SCORE_RETURNS_OK')


if __name__=='__main__':
    run()
