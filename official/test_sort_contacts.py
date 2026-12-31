"""Test stable order and full-field row equality with repeated keys."""
import numpy as np
from sort_contacts import FIELDS,validate

def test():
    rng=np.random.default_rng(120980)
    rejects=0
    for n in (8,47,520):
        for props in (True,False):
            keys=rng.integers(0,n//3,(n,))
            order=np.argsort(keys,kind='stable')
            assert (order!=np.arange(n)).any()
            orig=[rng.normal(size=(0 if not props and i>=10 else n,3 if 2<=i<=6 else 1)).astype(np.float32) for i in range(len(FIELDS))]
            got=[a[order].copy() if len(a) else a for a in orig]
            out=validate(keys,order,orig,got,keys[order])
            assert out['n']==n and out['same_key']>0 and out['moved']>0 and out['before']!=out['after']
            for i,v in enumerate(got):
                if not len(v):
                    continue
                bad=v.copy()
                bad[0,0]+=2
                r=got.copy()
                r[i]=bad
                try:
                    validate(keys,order,orig,r,keys[order])
                except AssertionError:
                    rejects+=1
                else:
                    raise AssertionError('row mismatch')
            pair=(np.flatnonzero(keys[order][1:]==keys[order][:-1]))[0]
            wrong=order.copy()
            wrong[pair:pair+2]=wrong[pair:pair+2][::-1]
            try:
                validate(keys,wrong,orig,[a[wrong] if len(a) else a for a in orig],keys[wrong])
            except AssertionError:
                rejects+=1
            else:
                raise AssertionError('tie order')
    assert rejects==75
    print('6 full cases and 75 reordered, mismatched fields or tie-order errors checked')

if __name__=='__main__':
    test()
