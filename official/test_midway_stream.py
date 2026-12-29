"""Synthetic draw checks for the late failure replay variants."""
from copy import deepcopy
import midway_stream as w


def sample(a,n,m):
    r=m in ('E','Z')
    return dict(reference=dict(dataset='mildbag',copies=w.DIGEST,recovery=w.STEMS[a][m].lower() if r else None),
                parent='base',initial='slots',first='first',
                actions=[dict(before=[1],after=[2],actions=['action']) for i in range(2)])


def test():
    for a in (88,):
        data={(m,n):sample(a,n,m) for m in w.CODES for n in (36,4000)}
        w.extra(a,data,w.CODES)
        w.extra(a,{k:v for k,v in data.items() if k[0]!='Z'},w.CODES[:-1])
        for m in ('E','Z'):
            for n in (36,4000):
                for k in ('before','after','actions','copies','recovery','parent'):
                    x=deepcopy(data)
                    r=x[m,n]
                    if k in ('before','after','actions'):
                        r['actions'][1][k][0]='altered'
                    elif k=='parent':
                        r[k]='alternate'
                    else:
                        r['reference'][k]='wrong'
                    try:
                        w.extra(a,x,w.CODES)
                    except AssertionError:
                        continue
                    else:
                        raise AssertionError((m,n,k))
    print('Initial random stream checks verified for 36 and 4000 updates')


if __name__=='__main__':
    test()
