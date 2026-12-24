import numpy as np
from reach_history import analyze,schedule,source,ARMS


def test():
    assert schedule(81)==[59,65,69,73,77,81]
    assert source('plain',69,False)==('long69moreplain69','moreplain69')
    assert source('tree',73,True)==('reach73tree72','r73tree72')
    assert source('plain',73,False)==('reach73plain73','r73plain73')
    assert source('plain',77,True)==('reach77plain76','r77plain76')
    rows=[]
    for m,last in zip(ARMS,(77,69)):
        for a,v in zip(schedule(last),[90,92,92,89,91]):
            rows.append(dict(method=m,age=1000*a,key=m+str(a),success=v,safety=100-v,timeout=0))
    obs=np.array([v['success'] for v in rows])/1024
    rng=np.random.default_rng(108)
    x=rng.standard_normal((500,len(rows)))*.03+obs
    report=analyze(rows,x)
    assert report['anchors']['plain77']==dict(previous='plain73',best='plain65')
    assert report['contrasts']['plain77-plain73']['net']==2
    assert report['contrasts']['plain77-plain65']['net']==-1
    assert report['comparisons']==28==len(report['contrasts'])
    diff=x-obs
    maximum=np.max([np.abs(diff[:,i]-diff[:,j]) for i in range(len(obs)) for j in range(i)],0)
    np.testing.assert_allclose(report['radius'],np.percentile(maximum,95))
    fixed=np.broadcast_to(obs,(500,len(obs)))
    assert analyze(rows,fixed)['radius']==0
    print('All-pair maximum, unequal histories, earlier peaks, ties and sign checks passed.')


if __name__=='__main__':
    test()
