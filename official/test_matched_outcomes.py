import numpy as np
from matched_outcomes import measure,OFF,PLAIN,OP,PO,OS,PS,specification


def main():
    rng=np.random.default_rng(330766)
    shape=(5,5,128)
    ids=rng.integers(0,53,shape)
    basis={}
    for i,m in enumerate([OFF,PLAIN,OP,PO,OS,PS]):
        s=np.ones(shape,int)
        s[:,:,:70+i*i]=0
        s[:,:,111:]=2
        t=rng.integers(1,350,shape)
        t[s==2]=375
        basis[m]=s,t
    counts,z=measure(basis,ids,True,200)
    g=lambda d:z[d]['clean']['net']
    assert g('native')==25 and g('network_at_official')==9*25
    assert g('network_at_plain')==-3*25 and g('interaction')==-12*25
    assert g('network_at_small')==9*25 and g('change_at_small')==8*25
    assert all(z[k]['timeout']['net']==0 for k in z)
    a,b=measure({k:v for k,v in basis.items() if k not in (OS,PS)},ids,False,200)
    assert all(counts[k]==r for k,r in a.items())
    assert set(b)==set(specification(False))
    for k,r in b.items():
        for f,t in r.items():
            assert t['net']==z[k][f]['net']
            assert np.allclose(t['macro']['interval'],z[k][f]['macro']['interval'])
    try:
        measure(basis,ids,False,200)
    except AssertionError:
        pass
    else:
        raise AssertionError('extra cells')
    print('two orders, interaction, same-noise control and paired resampling verified')


if __name__=='__main__':
    main()
