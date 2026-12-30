"""Counterfactual cost of perfectly matched releases at unchanged low and high margins."""
from pathlib import Path
import json, hashlib
import numpy as np
from boundary_stats import account, bootstrap, ARMS, AXES

SHA='2878cf314fb7f4f50605f6a24c585f51871395a9de8adb1ee7199aef4abdb06e'


def calc(x):
    delta,valid,low,high,y,cost,_=account(x)
    assert valid.all()
    # Costs keep the continuation marginals and all candidate fork probabilities.
    # A new coupling need not attain this relaxation.
    ref=cost[:,0:1]
    penalty=y[:,:,:1]*low[:,:,1:]/ref
    relaxed=1-(cost/ref-penalty)
    verify=(y[:,:,:1]*(y[:,0:1,1:]-high[:,:,1:]))/ref
    np.testing.assert_allclose(1-relaxed,verify,rtol=1e-12)
    np.testing.assert_allclose(delta[:,0:5],cost[:,1:]/ref-1,atol=1e-12)
    np.testing.assert_allclose(relaxed[:,:2],1-cost[:,:2]/ref,atol=1e-12)
    assert (penalty>=0).all()
    return np.stack((1-cost/ref,penalty,relaxed),axis=-1)[:,4:6]


def main():
    data=Path(__file__).with_name('boundary76formal.json').read_bytes()
    assert hashlib.sha256(data).hexdigest()==SHA
    h=json.loads(data)['held']
    assert h['available']==[21762,24614,431473,24614,21057]
    rows=np.array(h['measure'])
    assert rows.shape==(192,23)
    point=calc(rows.sum(0,keepdims=True))[0]
    err=calc(bootstrap(rows))-point
    se=err.std(0,ddof=1)
    assert se.min()>0
    q=np.quantile(abs(err/se).max((1,2,3)),.95)
    print('family=12, simultaneous=%.7f'%q)
    for i,a in enumerate(ARMS[4:]):
        for j,b in enumerate(AXES):
            v=point[i,j]
            np.testing.assert_allclose(-v[0],h['stats']['differences'][a+'-A'][b]['value'],atol=1e-12)
            print('|',a,'|',b,'|',end='')
            for num,r in zip(v,q*se[i,j],strict=True):
                print(' %+.3f [%+.3f, %+.3f] |'%(100*num,100*(num-r),100*(num+r)),end='')
            print()


if __name__=='__main__':
    main()
