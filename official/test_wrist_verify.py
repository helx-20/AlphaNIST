"""Exercise paired outcome counts and the separate static denominator."""
import json,numpy as np
from wrist_verify import panel,BASE,LEVEL,MULT


def check():
    gate=json.loads((BASE/'nudgeEffect120.json').read_bytes())
    names=list(gate['cases'])
    rng=np.random.default_rng(120429)
    for phase in ('formal','pilot'):
        count,levels=(4,LEVEL) if phase=='formal' else (1,(0,26,31))
        sim=rng.integers(0,5,(count,len(levels),50,MULT))
        times=rng.integers(1,8,sim.shape)
        rec=[dict(code=sim[j,i].ravel(),n=times[j,i].ravel(),j=j,k=k)
             for j in range(count) for i,k in enumerate(levels)]
        rows=panel(names,rec,dict(phase=phase),gate)['comparisons']
        original=sim.copy()
        sim[(sim==1)&(times>1)]=5
        for ix,k in enumerate(levels):
            for label,old in [('first',0),('again',-1)]:
                for q,u in enumerate(names):
                    b=rows[u][k][label]
                    a=sim[:,old,q].ravel()
                    y=sim[:,ix,q].ravel()
                    assert b['total']['gained']==sum(1 for m,n in zip(a,y) if m!=0 and n==0)
                    assert b['total']['lost']==sum(1 for m,n in zip(a,y) if m==0 and n!=0)
                    assert b['total']['counts'][1]==sum((original[:,ix,q]==1).ravel()&(times[:,ix,q]==1).ravel())
                    assert b['eligible']['total']==(count*MULT if not b['missed'] else 0)
                    for x,t in zip(a,y):
                        assert b['total']['matrix'][x][t]>=1
        json.dumps(rows,allow_nan=False)
        rec[0]['k']=31
        try:
            panel(names,rec,dict(phase=phase),gate)
        except AssertionError:
            pass
        else:
            raise AssertionError('interleaving accepted')
    print('matched',2*50*(5*4+3)*MULT)


if __name__=='__main__':
    check()
