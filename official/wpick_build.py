"""Derive the W continuation directly from the sealed R rollout, preserving PPO."""
import json
from pathlib import Path
import re
import subprocess
import sys
import packet_build as packet
from dense_build import BASE,MAIN,edit,sha,write,HERE

R='eb33ac5ef99bd01fc821cacf2dedf345d587dec9'
PICK='1a5a5d5d9e181c1bd71077dd1819200fdbd124da'
ADD=('wpick_rollout.py','pick_select.py','test_wpick_rollout.py')
CHECK=ADD+('wpick_build.py','PICK_TRAIN_CN.md')


def frozen(n,rev):
    raw=(HERE/n).read_bytes()
    assert raw==subprocess.check_output(['git','-C',str(HERE),'show',rev+':official/'+n]),n
    return raw


def derive():
    for n in packet.ADD+packet.TESTS:
        frozen(n,R)
    frozen('pick_select.py',PICK)
    a=packet.derive('mixed')
    before={k:sha(v) for k,v in a.items()}
    edit(a,'search_trial.py',("family='Mixed'","family='Wpick'"))
    edit(a,'commit_guard.py',('from packet_rollout import Intake','from wpick_rollout import Intake'),
         ("dist.get_rank(),'shuffle',target.folder","dist.get_rank(),'focus',target.folder"))
    assert {k for k in before if sha(a[k])!=before[k]}=={'search_trial.py','commit_guard.py'}
    for name in ADD:
        assert name not in a
        a[name]=(HERE/name).read_bytes()
    return a


def pack(tag,commit,op):
    assert tag=='wpick' and re.fullmatch('[a-f0-9]{40}',commit) and op in ('create','check')
    for n in CHECK:
        frozen(n,commit)
    body=derive()
    checked=write(Path('packet86wpickv1'),body,op=='create')
    return dict(tag=tag,commit=commit,base=BASE[MAIN],reference=R,picker=PICK,method='focus',files=checked)


if __name__=='__main__':
    print(json.dumps(pack(*sys.argv[1:]),sort_keys=True,indent=2))
