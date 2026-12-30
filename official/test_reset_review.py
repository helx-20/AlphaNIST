"""Check all seven contrasts, first-force equality, varying flags and histories."""
import numpy as np
from reset_review import report,PAIRS,TYPES


def trial(seed,n=350):
    rng=np.random.default_rng(seed)
    rows={}
    for k in range(5):
        v={q:np.zeros((n,w)) for q,w in zip(TYPES,[72,9,30,8],strict=True)}
        v.update(start=np.zeros((n,13)),task=np.arange(n)%5,post=np.zeros((n,21)),speed=np.zeros((n,7)),
                 prior=rng.random(n)<.3,y=np.zeros((n,6),bool))
        for q in TYPES:
            v['again_'+q]=np.zeros(n,bool)
            v[q][:,0]=(rng.random(n)<.05)
        v['post'][:,7]=rng.choice([0.,50.,50.000001,145.],n)
        v['post'][:,0]=rng.choice([0.,.00002,.003],n)
        v['y'][:,2]=v['post'][:,7]>50.
        rows[k]=v
    stats=report(rows,dict())
    for i,j in PAIRS:
        a,b=rows[i],rows[j]
        for k in ['equal','equal_live','live','all','other']:
            u=stats['pairs'][str(i)+str(j)][k]
            same=count=large=flip=0
            for h in range(n):
                eq=all(np.array_equal(a[p][h],b[p][h]) for p in [*TYPES,'start'])
                alive=not(a['prior'][h] or b['prior'][h])
                if not dict(equal=eq,equal_live=eq and alive,live=alive,all=True,other=not eq)[k]:
                    continue
                count+=1
                same+=int(eq)
                large+=int(abs(a['post'][h,0]-b['post'][h,0])>.001)
                flip+=int(a['y'][h,2]!=b['y'][h,2])
            assert (count,same,large,flip)==tuple(u[key] for key in ('n','equal','large','flip'))


if __name__=='__main__':
    for k in range(9):
        trial(k)
    print('verified 110250 paired flags including 50 N exact boundary')
