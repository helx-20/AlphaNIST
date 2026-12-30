"""Validate the XA source bindings and age, arm, and device checks."""
from pathlib import Path
import json
import subprocess
import sys
import flex_source as w
from five_banks import BANKS


def test():
    for name in ('boostflex',):
        for age in range(85,89):
            s=w.key(84,name,age)
            assert w.parse(s)==(84,name,age)
            assert [w.device(s,k) for k in BANKS]==[0,0,1,0,1]
        for label in ('w92'+name+'89','w88'+name+'84','w88'+name+'89','w88'+name+'85_',
                      'w88mildbag85','w88backmild85','w88plain85','w88boostbag85','w88forceback85','w88boostback85','w88stepwise85','w88boostfour85'):
            try:
                w.parse(label)
            except AssertionError:
                continue
            raise AssertionError(label)
        if '--live' in sys.argv:
            cmd=[sys.executable,str(w.HERE/'flex_source.py'),'probe',str(Path.cwd()),s]
            x,ages,key=json.loads(subprocess.check_output(cmd))
            assert ages==[85000,86000,87000,88000] and key==w.digest(w.HERE/'reachgrowplain84.json')
            print(name,x,ages,key[:12])
    print('flex source OK')


if __name__=='__main__':
    test()
