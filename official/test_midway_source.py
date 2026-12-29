"""Validate the E / Z source bindings and age, arm, and device checks."""
from pathlib import Path
import json
import subprocess
import sys
import midway_source as w
from five_banks import BANKS


def test():
    for name in ('shortboth','shorthalf'):
        for age in range(85,89):
            s=w.key(84,name,age)
            assert w.parse(s)==(84,name,age)
            assert [w.device(s,k) for k in BANKS]==[1]*5
        for label in ('w92'+name+'89','w88'+name+'84','w88'+name+'89','w88'+name+'85_',
                      'w88mildbag85','w88backmild85','w88plain85','w88readless85','w88readmore85'):
            try:
                w.parse(label)
            except AssertionError:
                continue
            raise AssertionError(label)
        if '--live' in sys.argv:
            cmd=[sys.executable,str(w.HERE/'midway_source.py'),'probe',str(Path.cwd()),s]
            x,ages,key=json.loads(subprocess.check_output(cmd))
            assert ages==[85000,86000,87000,88000] and key==w.digest(w.HERE/'reachgrowplain84.json')
            print(name,x,ages,key[:12])
    for code,key in [('P','halfplain'),('MR','halfback')]:
        for age in range(85,89):
            label='w88'+key+str(age)
            assert [w.evaluation(age,code,k)==label for k in BANKS]==[True,True,False,True,False]
            if '--live' in sys.argv:
                path,item=w.control(Path(sys.argv[1]),label,8741)
                assert w.digest(path)==item['sha']
                print(code,age,path.name,item['age'],item['sha'][:8])
    print('early recovery source OK')


if __name__=='__main__':
    test()
