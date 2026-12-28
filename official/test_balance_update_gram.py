"""Validate the replay audit independently of either GPU."""
from hashlib import sha256
from copy import deepcopy
from balance_update_gram import check,mutual,METHODS,TABLES,N,serial,perm_seed


def stamp(*x):
    return sha256(str(x).encode()).hexdigest()


def create(mode,i,r):
    data=dict(table=TABLES[0],index=i,rank=r,seed=97000000+20*i+r,nsteps=480,rows=4*N*32,
              count=[0,37,33,3,1],starts=N+37,slots=60,sd=.4,mass=1.,failed=1,
              projection=dict(columns=2,dim=1,gap=[1e-5]*4),scores=dict.fromkeys(METHODS,0),
              parameter=stamp('x'),lr=1e-4,initial=stamp(r,1),first_rng=stamp(r,2),resets=stamp(r,3),
              groups={},moments={})
    for m in METHODS:
        lines=data['groups'][m]=[]
        for j in range(4):
            rec=[]
            for k in range(2):
                seed=perm_seed(serial(i,j),r,k)
                rec.append(dict(seed=seed,order=stamp(seed),rates=[1e-4]*20,step=1680020,
                                normalization=stamp(r,m,j),actor=stamp(m,j,k),critic=stamp(m,j,k,1)))
            trial=None
            if mode=='pilot':
                rec.append(deepcopy(rec[0]))
                trial=dict(identical=True,rates=True,relative=0,peak=0)
            lines.append(dict(ids=stamp('ids',m,j),failure=int(j==0),mass=N*32,records=rec,
                              repeat=trial,updates=[stamp('u',m,j,k) for k in range(2)]))
    return data


def verify(rows,part,i):
    for r,x in enumerate(rows):
        check(x,part,i,r)
    mutual(rows)


def invalid(rows,part,i):
    try:
        verify(rows,part,i)
    except AssertionError:
        return
    raise AssertionError('accepted a changed record')


def test():
    for part,i in [('pilot',975000),('formal',976095)]:
        rows=[create(part,i,r) for r in (0,1)]
        verify(rows,part,i)
        for k,v in [('index',i+1),('table',TABLES[1]),('seed',12),('nsteps',479),
                    ('mass',1.1),('failed',2),('parameter',stamp(7)),('lr',.0002),('moments',{'bad':1})]:
            t=deepcopy(rows)
            t[0][k]=v
            invalid(t,part,i)
        for k,v in [('step',1680019),('order',stamp('bad')),('seed',4),('normalization',stamp('bad')),
                    ('rates',[1e-5]*20),('rates',[1e-4]*19),('actor',''),('critic','')]:
            t=deepcopy(rows)
            t[1]['groups']['balance'][1]['records'][1][k]=v
            invalid(t,part,i)
        t=deepcopy(rows)
        t[0]['groups']['shuffle'][1]['updates'][0]=stamp('one')
        invalid(t,part,i)
        t=deepcopy(rows)
        t[0]['groups']['shuffle'][2]['records'].pop()
        invalid(t,part,i)
        if part=='pilot':
            t=deepcopy(rows)
            t[0]['groups']['balance'][3]['repeat']['relative']=1e-4
            invalid(t,part,i)


if __name__=='__main__':
    test()
    print('step, random streams, paired model changes and negative checks passed')
