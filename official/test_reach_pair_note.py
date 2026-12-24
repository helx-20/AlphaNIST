"""Arithmetic and negative cases for the paired summary; no measured data needed."""
from reach_report import route
from reach_pair_note import render
from test_reach_source import fail


def synthetic(k):
    _,names,rules=route(k,'pair',k+5)
    counts={h:dict(clean=101000+(i*7)**2%600,safety=0,timeout=0) for i,h in enumerate(names)}
    for n in counts.values():
        n['safety']=102400-n['clean']
    pairs={}
    for metric in ('clean','safety','timeout'):
        pairs[metric]={}
        for name,terms in rules.items():
            total=sum(coef*counts[h][metric] for h,coef in terms.items())
            pairs[metric][name]=dict(net=total,by_bank=[total,0,0,0,0],by_task=[0,0,0,total,0],
                                     macro=dict(interval=[total/1024-.1,total/1024+.1]))
    s={}
    for kind in ('open','endpoint'):
        labels=[m+'_'+kind for m in ('plain','tree')]
        band={h:[pairs['clean'][h]['net']/1024+q for q in (-.12,.12)] for h in labels}
        s[kind]=dict(labels=labels,metric='clean',radius=.12,intervals=band)
    return dict(counts=counts,pairs=pairs,simultaneous=s)


def test():
    for k in (68,72,96):
        d=synthetic(k)
        body=render(d,k)
        net=d['pairs']['clean']['tree_plain_change']['net']
        assert f'{net:+,} 局' in body and f'reach{k+5}pair{k+5}.json' in body
        for kind in ('endpoint','open'):
            first=d['simultaneous'][kind]['intervals']['plain_'+kind]
            first[0]+=1e-5
            fail(render,d,k)
            first[0]-=1e-5
        d['pairs']['timeout']['tree_plain_change']['by_bank'][2]+=1
        fail(render,d,k)
    print('Paired endpoints, simultaneous widths and per-bank failure arithmetic passed.')


if __name__=='__main__':
    test()
