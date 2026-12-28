"""Check direction masks and coverage labels without rollout data."""
from cache_note import md


def test():
    items={j+'_'+m:dict(point=-.1,lo=-.15,hi=-.05) for j in ('sweep','update') for m in
           ('variance','error','shift','projection','orthogonal','B','C')}
    for k in ('mini_variance','mini_error','mini_permuted','mini_shuffle','update_order','update_remainder'):
        items[k]=dict(point=-.5,lo=-.7,hi=-.3)
    levels={k:[1.2,1.1] for k in ('mini','sweep','permuted','shuffle','update','order','remainder')}
    x=dict(slots=10,available=200,count=97,from_warm=60,from_batch=37,clock=23.2,error=3e-6,
           M=[[128,2,4,1],[0,0,0,0]],MR=[[110,1,2,3],[18,3,2,1]])
    gate={k:dict(halves=False,improves=True,direction=False) for k in ('mini','sweep','update')}
    a=dict(items=items,levels=levels,coverage=[dict(rank=r,**x) for r in range(2)],
           seed=982064,paired=64,family=20,missing=[],gate=gate,critical=2.799997)
    text=md(a)
    assert 'MR 重开 | 36 | 6 | 4 | 2' in text and '2.80000' in text and text.count('暂不能')==2
    for key in ('update_projection','update_orthogonal'):
        del items[key]
        a['missing'].append(key)
    gate['sweep']['direction']=True
    text=md(a)
    assert text.count('不可估')==2 and '18 项可估' in text and text.count('暂不能')==1
    print('Synthetic archive report and missing-direction cases passed')


if __name__=='__main__':
    test()
