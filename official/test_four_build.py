"""Check X4 byte-for-byte against its two source arms from the sealed tree."""
import subprocess
from four_build import HERE,combine,xr,four,sha


def main():
    rev=subprocess.check_output(['git','-C',str(HERE),'rev-parse','HEAD'],text=True).strip()
    x,f=xr.files('boostback',rev),four.files('holdfour',rev)
    t,a=combine(x,f)
    assert all(t[key]==f[0][key] for key in f[0] if key not in ('starts.json','dense_pin.py','dense_bag.py','search_trial.py'))
    assert all(t[key]==x[0][key] for key in ('starts.json','dense_pin.py','dense_bag.py'))
    assert a['clock_check.py']==f[1]['clock_check.py']
    assert b"recovery='boostfour'" in a['more_audit.py']
    assert b"dataset='boostbag'" in a['more_audit.py']
    assert b'boostback' not in t['boost_initial.py']
    for src,key in [(x[0],'starts.json'),(f[0],'search_trial.py'),(x[0],'pool_catalog.py'),
                    (f[0],'commit_guard.py'),(x[1],'more_audit.py'),(f[1],'more_state.py')]:
        old=src[key]
        src[key]=old.replace(b'False)',b'True)') if key=='commit_guard.py' else old+b' '
        try:
            combine(x,f)
        except AssertionError:
            pass
        else:
            raise AssertionError(key)
        finally:
            src[key]=old
    print('X4 payload, recovery, initial draw guard, audit and six corruption tests OK',sha(t['starts.json']))


if __name__=='__main__':
    main()
