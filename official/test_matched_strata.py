"""Match marginal laws exactly. Check the RJ45 bound across every reset batch."""
import numpy as np
import torch

from online_starts import OnlineStarts,propose
from reset_strata import MATCHED_STRATA,verify_last_task
from risk_bands import groups
from search_trial import Trial,ONLINE
from target_reset import TestStarts
from test_online_starts import test as simulate,reject


def test():
    torch.set_num_threads(1)
    gen=torch.Generator().manual_seed(853)
    cells=torch.randint(35,(8192,),generator=gen)
    cells[-47:]=4
    task=cells%5
    prob=torch.randn(len(cells),3,generator=gen).softmax(1)
    n=torch.randint(2000,(len(task),),generator=gen).double()
    t=n*torch.randint(1,351,(len(task),),generator=gen)
    h=torch.stack([t,n,(task==4)*n],1)
    assert MATCHED_STRATA=={'bandstrata':'bandtotal','taskstrata':'bytask'}
    assert len(set(ONLINE))==len(ONLINE)
    for m,base in MATCHED_STRATA.items():
        assert m in ONLINE and Trial(m,144,1000).arm=='control'
        info=None
        if m=='bandstrata':
            info=dict(groups=groups(cells,prob,m),probabilities=prob)
        q=propose(cells,h,m,info)
        assert torch.equal(q,propose(cells,h,base,info))
        s=OnlineStarts(cells,735011,m,info)
        old=torch.get_rng_state().clone()
        assert torch.equal(s.draw(4096),TestStarts(cells,735011).draw(4096))
        s._set_law(1950,q)
        desired=np.lexsort((np.arange(len(q)),(q/s.p).numpy(),task.numpy()))
        assert np.array_equal(s.order.numpy(),desired)
        assert torch.equal(s.ratio,(s.p/q).float())
        starts=[]
        tasks=[]
        for tick,k in enumerate((0,1,2,13,128,0,13,17,4096,60000,4096),1950):
            s.ticks=tick-1
            ids=s.draw(k)
            starts.extend([tick]*k)
            tasks.extend(task[ids].tolist())
        assert torch.equal(old,torch.get_rng_state())
        result=verify_last_task(np.array(starts),np.array(tasks),float(q[task==4].sum()))
        assert result['batches']==9 and result['draws']==len(starts) and result['max_error']<1
        assert result['variance']<result['iid_variance']*.001
        if m=='bandstrata':
            c=torch.arange(13,dtype=torch.int32)
            info=dict(groups=groups(c,prob[:13],m),probabilities=prob[:13])
        simulate(method=m,band_info=info)
    good=np.array([0,1,2,3,4,4,3,2,1,0])
    start=np.arange(len(good))//5+1
    assert verify_last_task(start,good,.2)['max_error']==0
    reject(lambda:verify_last_task(start,np.sort(good),.2))
    reject(lambda:verify_last_task(start-1,good,.2))
    print('MATCHED_STRATA_OK')


if __name__=='__main__':
    test()
