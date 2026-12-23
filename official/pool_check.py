"""Per-direction checks against the same set of original source lanes."""
import math


def review(result):
    assert result['per_pair']==64 and not any(result['termination_mismatch'].values())
    assert result['copy_error']['max']<=2.e-5
    pairs={(r['source'],r['destination']):r for r in result['results']}
    assert len(result['results'])==len(pairs)==25
    worst={}
    for i in range(5):
        ref=pairs[i,i]
        for j in range(5):
            row=pairs[i,j]
            assert row['pairs']==64 and row['live']==ref['live'] and row['live']>0
            for key in ('policy','perception','reward'):
                def stat(r):
                    return r[key] if key=='reward' else r['observation'][key]
                ctrl=stat(ref)
                x=stat(row)
                assert x['n']==(64 if key=='reward' else row['live'])
                for metric,floor in [('mean',2.e-4),('median',2.e-5),('max',2.e-3)]:
                    if key=='reward':
                        floor*=.01
                    v=x[metric]
                    label=key+'_'+metric
                    assert math.isfinite(v) and v>=0
                    assert v<=max(floor,ctrl[metric]*(8 if metric=='max' else 4)),(i,j,label,v,ctrl[metric])
                    if i!=j and (label not in worst or worst[label]['value']<v):
                        worst[label]=dict(source=i,destination=j,value=v,same=ctrl[metric])
    return worst
