"""Read the old manifests. Bind the two supplementary training arms and the device-specific file aliases."""
from copy import deepcopy
import json
import midway_panel as w
from five_banks import BANKS


def test():
    errors=0
    for a in w.AGES:
        previous=json.loads((w.HERE/f'hundredPoint{a}.json').read_bytes())['training']
        for codes in [w.CODES[:3],w.CODES]:
            names=[w.at(a,m)[0] for m in codes]
            train={k:deepcopy(previous[k]) for k in names[:2]}
            for m,t in zip(codes[2:],names[2:],strict=True):
                clone=deepcopy(train[names[1]])
                clone.update(dataset='mildbag',assignment=t[3:-2],pilot='pilot'+m,sha='model'+m)
                train[t]=clone
            w.match(a,train,previous,codes)
            for m,n in zip(codes,names,strict=True):
                for bank in BANKS:
                    e=w.early.evaluation(a,m,bank)
                    assert (n==e)==(w.at(a,m)[1].device(n,bank)==1)
                fields=['age','sha','pilot','copies','first','parent','initial','receipt','entropy_on','entropy_off']
                if m in ('E','Z'):
                    fields+=['assignment','dataset','recovery']
                for key in fields:
                    r=deepcopy(train)
                    if key in ('pilot','sha'):
                        r[n][key]=r[names[2 if m=='P' else 0]][key]
                    else:
                        r[n][key]='mutated'
                    try:
                        w.match(a,r,previous,codes)
                    except AssertionError:
                        errors+=1
                    else:
                        raise AssertionError((m,n,key))
    print('midway panels',errors,'rejected')


if __name__=='__main__':
    test()
