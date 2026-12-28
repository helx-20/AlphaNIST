import numpy as np
from subset_rows import labels,tally,report,inspect


def main():
    import itertools
    for seq in itertools.product([-1,0,1],repeat=7):
        arr=np.array(seq)[:,None]
        out=labels(arr>=0,arr==1)[:,0]
        expected=[next((v for v in seq[i:] if v>=0),2) for i in range(len(seq))]
        assert out.tolist()==expected
    r=np.random.default_rng(11)
    shape=(32,32)
    stop=r.random(shape)<.25
    fail=stop&(r.random(shape)<.3)
    task=r.integers(0,5,shape)
    w=r.uniform(.1,2.3,shape)
    adv=r.normal(size=shape)
    p=r.random(shape)
    x=np.asarray(tally(stop,fail,task,w,adv,p))
    assert x[0,:,1].sum()==stop.sum()-fail.sum()
    np.testing.assert_allclose(x[1,:,2].sum(),w[fail].sum())
    inspect(dict(account=x,row_square=p.sum(),failure=fail.sum()),32)
    y=np.asarray(tally(stop,fail,task,w,adv*.8,p*.44))
    info=report([x,x,y])
    np.testing.assert_allclose(sum(info['portion']),-.56)
    np.testing.assert_allclose(info['weighted']+info['rest'],-.56)
    for key in ('failure','row_square'):
        try:
            bad=dict(account=x,row_square=p.sum(),failure=fail.sum())
            bad[key]+=1
            inspect(bad,32)
        except AssertionError:
            continue
        raise AssertionError(key)
    print('all 2187 short histories, five jobs, visible terminal rows, open tails and two-factor split passed')


if __name__=='__main__':
    main()
