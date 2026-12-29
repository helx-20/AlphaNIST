"""Synthetic draw checks for the two late recovery continuations."""
from copy import deepcopy
import sustain_stream as w


def sample(a,n,m):
    r=m in ('T8','T24')
    return dict(reference=dict(dataset='mildbag',copies=w.DIGEST,recovery=w.STEMS[a][m].lower() if r else None),
                parent=m if a==92 else 'base',initial='slots',first='first',
                actions=[dict(before=[1],after=[2],actions=[m if a==92 else 'action']) for i in range(2)])


def test():
    for a in (88,92):
        data={(m,n):sample(a,n,m) for m in w.CODES for n in (36,4000)}
        w.extra(a,data)
        for m in ('T8','T24'):
            for n in (36,4000):
                for k in ('before','after','actions','copies','recovery','parent'):
                    x=deepcopy(data)
                    r=x[m,n]
                    if k in ('before','after','actions'):
                        r['actions'][1][k][0]='altered'
                    elif k=='parent':
                        r[k]='alternate' if a==88 else x['T24' if m=='T8' else 'T8',n][k]
                    else:
                        r['reference'][k]='wrong'
                    try:
                        w.extra(a,x)
                    except AssertionError:
                        assert k!='actions' or a==88
                    else:
                        assert k=='actions' and a==92
    print('Initial random stream checks verified for both stages')


if __name__=='__main__':
    test()
