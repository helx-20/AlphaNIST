"""Compare the block join to a small chronological simulator."""
import numpy as np

from task_exposure import account


def reject(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError('accepted altered trajectory')


def test():
    cells=np.arange(35,dtype=np.int32)
    g=np.random.default_rng(145)
    shape=(7,4,6)
    data=g.normal(size=(shape[0],3,*shape[1:])).astype(np.float32)
    data[:,2]=0.
    group=np.empty(shape,dtype=np.int32)
    ledger=[]
    ticks=shape[0]*shape[1]
    for lane in range(shape[2]):
        t=0
        while True:
            slot=int(g.integers(0,len(cells)))
            end=min(t+int(g.integers(1,13)),ticks)
            result=0 if end==ticks and lane%2==0 else 1
            weight=np.float32(g.uniform(.1,2.0))
            ledger.append([end,lane,slot,end-t,result,weight.view(np.int32),len(ledger)])
            for j in range(t,end):
                i,k=divmod(j,shape[1])
                data[i,2,k,lane]=weight
                group[i,k,lane]=cells[slot]%5
            if end==ticks:
                if result:
                    ledger.append([ticks,lane,slot,0,0,weight.view(np.int32),len(ledger)])
                break
            t=end
    rows=np.asarray(ledger,dtype=np.int32)
    g.shuffle(rows)
    ref=np.zeros((7,5))
    for grp,(r,a,w) in zip(group,data.astype(np.float64),strict=True):
        co=(w/w.mean()).astype(np.float32).astype(np.float64)
        values=(np.ones_like(w),w,co,r**2,r**2*co,abs(a),abs(a)*co)
        for i in range(5):
            ref[:,i]+=[x[grp==i].sum() for x in values]
    for block in (1,2,5,7,16):
        np.testing.assert_allclose(account(cells,rows,data,block),ref,rtol=1e-12)
    broken=data.copy()
    broken[2,2,3,1]*=.99
    reject(lambda:account(cells,rows,broken))
    bad=rows.copy()
    bad[0,3]+=1
    reject(lambda:account(cells,bad,data))
    print('TASK_EXPOSURE_OK')


if __name__=='__main__':
    test()
