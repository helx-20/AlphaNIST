"""Independently test the persisted null evidence at the analysis boundary."""
from refit_report import signed_record


def test():
    meta={'rank':0,'index':13910,'gpu':0}
    z=dict(t=544,paths=1,full_gap=0.,full_relative=0.,reference_norm=0.,
           difference_norm=0.,both_zero=True,nonzero_mass=0)
    assert signed_record(z,meta)==dict(**meta,**z)
    non=dict(z,both_zero=False,reference_norm=2.,difference_norm=.001,full_relative=.0005,nonzero_mass=6)
    assert signed_record(non,meta)['paths']==1
    for k,v in [('reference_norm',.1),('full_relative',.2),('difference_norm',1.e-12),
                ('both_zero',False),('nonzero_mass',-1),('full_gap',1.),('paths',0),('t',321),
                ('reference_norm',float('inf')),('difference_norm',float('nan'))]:
        try:
            signed_record(dict(z,**{k:v}),meta)
        except AssertionError:
            continue
        raise AssertionError(k)


if __name__=='__main__':
    test()
    print('NULL_EVIDENCE_OK')
