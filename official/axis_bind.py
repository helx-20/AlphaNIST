"""Build standalone readers and runners from the already certified primary route scripts."""
from pathlib import Path
import argparse
from hashlib import sha256

PARENT='a006e96f57873ed1c60562b60ed378e8dc30cc6d7eacb476d59c019e6c9f6db3'


def one(s,a,b):
    assert s.count(a)==1
    return s.replace(a,b)


def files(b):
    m=(b/'list.sha').read_bytes()
    assert sha256(m).hexdigest()==PARENT
    for line in m.decode().splitlines():
        h,f=line.split()
        assert Path(f).name==f and sha256((b/f).read_bytes()).hexdigest()==h
    run=one((b/'noise_route.py').read_text(),'from bridge_rules import','from axis_router import')
    run=one(run,'from high_router import Router','from axis_router import Router')
    run=one(run,'env.device,n)"',"env.device,n,code=spec['code'])"+chr(34))
    rd=one((b/'bridge_read.py').read_text(),'from bridge_rules import','from axis_router import')
    rd=one(rd,'    assert len(raw[\'trials\'])==8','    from axis_router import rearrange\n    sigmas=rearrange(sigmas,code)\n    assert len(raw[\'trials\'])==8')
    rd=one(rd,"    if code in ('old','new'):\n        assert new==(0 if code=='old' else n)",
           "    assert code in ('four','other','mfour','mother') and new==(n if code.startswith('m') else 0)")
    return {'axis_run.py':run,'axis_read.py':rd}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('original',type=Path)
    p.add_argument('dst',type=Path)
    a=p.parse_args()
    for f,s in files(a.original).items():
        compile(s,f,'exec')
        with (a.dst/f).open('x') as out:out.write(s)
