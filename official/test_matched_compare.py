"""Regression checks for change in success as measured on the same starts."""
from matched_compare import *

def test():
    rng=np.random.default_rng(146)
    shape=(5,5,4096)
    slots=np.tile(np.arange(2048),50).reshape(shape)
    d={'base':np.full(shape,2)}
    for t,runs in RUNS.items():
        for k in runs:
            for i in ('new','high'):
                if t==121 and i=='new':continue
                d[version(k,i)]=rng.integers(0,3,size=shape)
    for part in ('116','118','120','all'):
        stats=compute(part,d,slots,200)['stats']
        pairs=comparisons(part)
        assert stats['family']==len(pairs)
        for a,b in pairs:
            key=a+'-'+b
            val=stats['items'][key]
            pos=int(np.count_nonzero((d[a]==0)&(d[b]!=0)))
            neg=int(np.count_nonzero((d[a]!=0)&(d[b]==0)))
            assert val['net']==pos-neg and val['saved']==pos and val['lost']==neg
            assert val['joint'][0]<=val['pp']<=val['joint'][1]
        assert all(val['pp']>0 for k,val in stats['items'].items() if k.endswith('-base'))
    try:layout('121')
    except AssertionError:pass
    else:raise AssertionError('supplement is not a new age')
    print('PAIR_75_OK')

if __name__=='__main__':test()
