from copy import deepcopy
from pathlib import Path
import sys,json
import numpy as np
from proposal_cross_cost import aggregate,contrast,extract


def rejected(fn):
    try:fn()
    except AssertionError:return
    raise AssertionError('invalid copy ledger accepted')


def run(folder):
    a,b=[json.loads((folder/(k+'LedgerS74U4000.json')).read_bytes()) for k in ['sprint','fixed']]
    work=extract(a,b,74)
    assert work['n']==[1081168,1147616] and work['cost']==[56326665,45363991]
    x,y=work['grid']
    assert round(y[0],2)==53.44 and round(y[1],2)==39.53
    assert all(u>v for u,v in zip(*work['mean'],strict=True))
    assert abs((y[0]-x[0]+y[1]-x[1])/2-sum(work['mix']))<1.e-11
    assert abs((x[1]-x[0]+y[1]-y[0])/2-sum(work['within']))<1.e-11
    assert work==extract(a,b,74)
    nv={'copies':[1]*5,'steps':[11,11,13,16,16]}
    nc={'copies':[2,1,3,5,7],'steps':[22,11,39,80,112]}
    assert not any(contrast(nv,nc)['within'])
    nv2={**nv,'steps':[8]*5}
    assert not any(contrast(nv,nv2)['mix'])
    out=aggregate(work,contrast(nv,nc))
    assert out['n']==[1081173,1147634]
    assert np.isclose(out['grid'][0][0],(56326665+67)/1081173)
    for key in ('steps','selected','total_steps','replaced'):
        z=deepcopy(b)
        z['arms']['fixedfork']['total'][key]+=1
        rejected(lambda:extract(a,z,74))
    z=deepcopy(a)
    z['traffic']['groups']['sprint']['by_task'][1]['steps']-=1
    rejected(lambda:extract(z,b,74))
    z=deepcopy(b)
    z['arms']['fixedfork']['start']='0'*64
    rejected(lambda:extract(a,z,74))
    print('74/75 copy counts, pooled costs, mix and duration attribution OK')


if __name__=='__main__':
    run(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
