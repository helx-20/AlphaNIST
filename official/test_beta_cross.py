"""Same-slot checks for the entropy schedule. No simulation or training."""
import numpy as np
from beta_cross import analyze,CODES,AGES,arms,OPEN,ZERO,LOW


def test():
    rng=np.random.default_rng(371)
    shape=(5,5,4096)
    slots=np.arange(102400,dtype=np.int64).reshape(shape)%7506
    old=rng.choice([0,1,2],size=shape,p=[.99,.009,.001])
    r={(a,v,c):rng.choice([0,1,2],size=shape,p=[.99,.009,.001])
       for a in AGES for v in arms(a) for c in CODES}
    r[114,LOW[1],'high']=r[114,OPEN[1],'high'].copy()
    r[114,ZERO[0],'new']=old
    for ages in ((114,),AGES):
        d={k:x for k,x in r.items() if k[0] in ages}
        t=analyze(slots,old,d,ages,reps=100)
        assert len(d)==(18 if len(ages)==1 else 66)
        assert t['primary']['family']==(18 if len(ages)==1 else 42)
        assert t['secondary']['family']==(26 if len(ages)==1 else 84)
        for k,items in t['paired'].items():
            if k.startswith('change'):
                _,v,c=k.split('_')
                pair=d[120,v,c],d[115,v,c]
            else:
                a,v,x,y=k.split('_')
                a=int(a)
                if y=='old':pair=d[a,v,x],old
                elif x=='high':pair=d[a,v,x],d[a,v,y]
                else:pair=d[a,v,y],d[a,x,y]
            ok,was=(arr==0 for arr in pair)
            assert items['saved']==(ok&~was).sum() and items['lost']==(~ok&was).sum()
            stats=t['primary']['items'] if k in t['primary']['items'] else t['secondary']['items']
            assert abs((ok.mean()-was.mean())*100-stats[k]['pp'])<1.e-10
        assert t['primary']['items']['114_fcjd_fcha_high']['joint'] is None
        assert t['secondary']['items']['114_fnhz_new_old']['joint'] is None
        for bad in (dict(r,missing=old),{k:v for k,v in d.items() if k!=(114,LOW[2],'new')},
                    {**d,(114,OPEN[2],'high'):old+7}):
            try:analyze(slots,old,bad,ages,reps=100)
            except AssertionError:pass
            else:raise RuntimeError('bad input')
    print('BETA_42_OK')


if __name__=='__main__':test()
