"""Check both halves and reject inconsistent model labels, lineage and risk state."""
from copy import deepcopy
import json
import force_panel as w
from five_banks import BANKS


def training(a):
    k=min(a,90)
    data=json.loads((w.HERE/f'hundredPoint{k}.json').read_bytes())
    roots=[w.BASE]+[w.at(a,c)[0] for c in w.CODES]
    train=dict(zip(roots[:4],data['training'].values(),strict=True))
    for t,m in zip(roots[1:],w.CODES,strict=True):
        if m in ('C','CR'):
            clone=deepcopy(train[roots[2+(m=='CR')]])
            clone.update(dataset=t[3:-2],recovery=(m=='CR'),copies=w.early.DIGEST,
                         pilot='pilot'+m,sha='model'+m)
            if a>88:
                clone.update(origin=w.at(88,m)[0][3:-2],parent='model'+m)
            train[t]=clone
        train[t].update(age=a*1000,entropy_on=(a-w.origin(a))*1000)
        assert [w.at(a,m)[1].device(t,x) for x in BANKS]==[0,0,1,0,1]
    return train


def check_outcomes():
    import numpy as np
    keys=[]
    for step in (1,2,5,6,374,375):
        for mask in range(16):
            a,f,o,g=[(mask>>j)&1 for j in range(4)]
            if not mask and step!=375:
                continue
            c=(1 if step==1 else 2 if step<=5 else 3) if f else (4 if a or o else 0 if g else 5)
            y=np.array([[a,f,o,g,int(step==375)]])
            assert w.types(y,np.array([step]))[0]==c
            keys.append(c)
    x=np.resize(keys,(5,5,4096))
    y=np.flip(x,axis=-1)
    m=np.array(w.transfers(x,y))
    np.testing.assert_array_equal(m.sum(1).T,w.counts(y))
    np.testing.assert_array_equal(m.sum(2).T,w.counts(x))
    print(len(keys),'timestamp / flag cases and 5 paired transfer tables OK')


def test():
    check_outcomes()
    for a in w.AGES:
        train=training(a)
        previous=training(88)
        w.match(a,train,previous)
        keys=['sha','age','parent','pilot','recovery','copies','dataset','entropy_on','entropy_off']
        keys+=['first','receipt','initial'] if a<=88 else ['initial_lr','initial_risk','origin']
        for m in ('C','CR'):
            for key in keys:
                q=deepcopy(train)
                n=w.at(a,m)[0]
                q[n][key]=q[w.BASE]['sha'] if key=='sha' else ('pilotM' if key=='pilot' else 'bad')
                if key=='pilot':
                    q[n][key]=q[w.at(a,'M')[0]][key]
                try:
                    w.match(a,q,previous)
                except AssertionError:
                    continue
                raise AssertionError((m,a,key))
    print('Eight paired panels and 192 counterexamples verified with synthetic metadata')


if __name__=='__main__':
    test()
