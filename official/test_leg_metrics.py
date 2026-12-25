"""Detect invalid claims of identical parents or mismatched random streams."""
from copy import deepcopy
from leg_metrics import check
from renew_traffic import check_origins


def reject(fn,*args):
    try:
        fn(*args)
    except AssertionError:
        return
    raise AssertionError('unexpected acceptance')


p=([0,1],'a',[[0,1,2],[3,4,5]])
q=([2,3],'b',[[0,6,7],[3,8,9]])
check_origins(dict(plain=p,head=p,duration=p),74)
check_origins(dict(plain=p,price=q),76)
reject(check_origins,dict(plain=p,price=p),76)
reject(check_origins,dict(plain=p,price=q),74)
bad=deepcopy(q)
bad[2][1][0]=6
reject(check_origins,dict(plain=p,price=bad),76)
base=dict(bank='b',sim='s',fit='f',center='c',limit=20,rule='price')
old=dict(**base,age=76000,model=dict(sha='A'),lr=.0001,changes=[dict(network='B')],refresh=[dict(q=[.4,.6])])
row=dict(**base,age=76036,parent='A',start='A',initial_lr=.0001,reference=dict(model='B',q=[.4,.6]),
         entropy_on=36,updates=36,solver_faults=0,entropy_off=0,ranks=[dict(seed=76),dict(seed=77)],arm='tree')
check(old,row,'price',36)
for k,x in dict(age=76035,parent='B',start='B',initial_lr=0,center='x',fit='y',rule='head',limit=19,
                reference=dict(model='B',q=[.5,.5]),ranks=[dict(seed=77),dict(seed=76)]).items():
    reject(check,old,dict(row,**{k:x}),'price',36)
print('restart, seed, sampler and selection checks passed')
