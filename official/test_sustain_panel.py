"""Check both halves and reject inconsistent model labels, lineage and risk state."""
from copy import deepcopy
import json
import sustain_panel as w
from five_banks import BANKS


def training(a):
    k=min(a,90)
    data=json.loads((w.HERE/f'hundredPoint{k}.json').read_bytes())
    roots=[w.BASE]+[w.at(a,c)[0] for c in w.CODES]
    train=dict(zip(roots[:4],data['training'].values(),strict=True))
    for t,m in zip(roots[1:],w.CODES,strict=True):
        if m in ('T8','T24'):
            clone=deepcopy(train[roots[2+(m=='T24')]])
            clone.update(dataset='mildbag',assignment=t[3:-2],recovery=True,copies=w.early.DIGEST,
                         pilot='pilot'+m,sha='model'+m)
            if a>88:
                clone.update(origin=w.at(88,m)[0][3:-2],parent='model'+m)
            train[t]=clone
        train[t].update(age=a*1000,entropy_on=(a-w.origin(a))*1000)
        assert [w.at(a,m)[1].device(t,x) for x in BANKS]==[0,0,1,0,1]
    return train


def test():
    for a in w.AGES:
        train=training(a)
        previous=training(88)
        w.match(a,train,previous)
        keys=['sha','age','parent','pilot','recovery','copies','dataset','assignment','entropy_on','entropy_off']
        keys+=['first','receipt','initial'] if a<=88 else ['initial_lr','initial_risk','origin']
        for m in ('T8','T24'):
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
    print('Eight paired panels and 208 counterexamples verified with synthetic metadata')


if __name__=='__main__':
    test()
