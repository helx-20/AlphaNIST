"""Check registered comparisons, clustered resampling and the two separate speed criteria."""
from pathlib import Path
import numpy as np

from long_paired import age,paired,paths,plan
from long_suite import ARMS,ROLL_KEYS,original


def reject(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError('unexpected input accepted')


def run():
    root=Path('/test')
    assert age('weaklong')==age('rolling54')==54 and age('endbonus')==59
    assert original(root,8741,'plain56')==(root/'validation8741','ExtendOrdinaryS68U5000-56000')
    assert original(root,2454100,'plain58')==(root/'fiveBanks/2454100','plain58')
    assert paths(root,'rolling','weaklong',8741)==(root/'transport50/review/develop17/fiveBanks/8741','weaklong')
    reject(lambda:age('bonus54'))
    slots=np.broadcast_to(np.arange(120)//2,(5,5,120))
    def make(clean,fast):
        y=np.zeros_like(slots)
        y[:,:,clean:]=2
        t=np.where(y==2,375,150)
        t[:,:,:fast]=99
        return np.stack((y,t))
    for study,(machine,arms) in ARMS.items():
        panel={m:make(90,70) for m in arms}
        assert all(m in arms and b in arms for m,b in plan(study))
        reject(lambda:paired({k:v for k,v in panel.items() if k!='ordinary'},slots,study,100))
        if study=='entropy':
            panel['bonus59']=make(90,80)
            out=paired(panel,slots,study,100)
            assert out['checks']['by100_positive'] and not out['checks']['slowing_mitigated']
            panel['bonus59']=make(106,70)
            out=paired(panel,slots,study,100)
            assert out['checks']['timeout_negative'] and not out['checks']['slowing_mitigated']
            panel['bonus59']=make(106,80)
            out=paired(panel,slots,study,100)
            assert out['checks']['slowing_mitigated'] and out['checks']['clean_over_start']
            assert out['primary']=='bonus59_minus_plain59'
        elif study=='rolling':
            for k,count in zip(ROLL_KEYS,(80,90,100,95,96,97),strict=True):
                panel[k]=make(count,70)
            out=paired(panel,slots,study,100)
            assert out['checks']['steps']==[250,250,-125,25,25]
            assert out['checks']['final_over_self54'] and not out['checks']['strictly_increasing']
            assert out['primary']=='rolling59_minus_rolling54'
        else:
            panel['endzero']=make(98,70)
            out=paired(panel,slots,study,100)
            assert out['primary']=='endzero_minus_endbonus' and out['checks']['endzero_over_bonus']
        assert out['pairs'][out['primary']]['slots']['total']==1500
        bad=panel['ordinary'].copy()
        bad[1,0,0,100]=200
        reject(lambda:paired({**panel,'ordinary':bad},slots,study,100))


if __name__=='__main__':
    run()
    print('LONG_PAIRED_OK')
