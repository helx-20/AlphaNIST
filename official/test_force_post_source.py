"""Validate the C / CR second-stage source bindings and age, arm, and device checks."""
from pathlib import Path
import json
import subprocess
import sys
import force_post_source as w
from five_banks import BANKS


def test():
    for name in ('forcestay','forcefresh'):
        for age in range(89,93):
            s=w.key(88,name,age)
            assert w.parse(s)==(88,name,age)
            assert [w.device(s,k) for k in BANKS]==[0,0,1,0,1]
        for label in ('w92'+name+'88','w88'+name+'88','w92'+name+'93','w92'+name+'89_',
                      'w92stayfresh89','w92stayback89','w92plain89'):
            try:
                w.parse(label)
            except AssertionError:
                continue
            raise AssertionError(label)
        if '--live' in sys.argv or name in sys.argv:
            cmd=[sys.executable,str(w.HERE/'force_post_source.py'),'probe',str(Path.cwd()),s]
            x,ages,key=json.loads(subprocess.check_output(cmd))
            assert ages==[89000,90000,91000,92000] and key==w.digest(w.HERE/f'next97{w.bags.ARMS[name][0]}88.json')
            print(name,x,ages,key[:12])
    print('post source OK')


if __name__=='__main__':
    test()
