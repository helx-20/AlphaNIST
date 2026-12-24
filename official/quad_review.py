"""Rebuild the 4-rank verifier from the 72k audit, retaining the original 2-rank verifiers."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys

import reach_review
import quad_build

TRAIN='79c279d1177c6444479784300dcdab9c5b252de2'


def files(pin):
    here=Path(__file__).resolve().parent
    ref=quad_build.build(here.parent,pin,False)
    assert ref['parent']==quad_build.RECEIPT
    data={k:v.decode() for k,v in reach_review.files(pin).items() if not k.startswith('test_')}
    data['quad_check.py']=(here/'quad_check.py').read_text()
    data['light_report.py']=(pin/'light_report.py').read_text()

    def change(file,a,b,n=1):
        assert data[file].count(a)==n,(file,a,data[file].count(a))
        data[file]=data[file].replace(a,b)

    state='more_state.py'
    change(state,reach_review.OPEN_TRAIN,TRAIN)
    change(state,'SEEDS=(74,75)','SEEDS=(74,75,76,77)')
    change(state,'Search{name.capitalize()}','Quad{name.capitalize()}')
    change(state,'    assert name in PARENTS',"    assert name=='growplain' and name in PARENTS")
    change(state,'    entry=PARENTS[name]','    entry=PARENTS[name]\n    assert arm=="control"')
    change(state,'_,stem,g,h,sim,code=header.split()','_,stem,g,h,x,y,sim,code=header.split()\n    assert (g,h,x,y)==("0","1","6","7")')
    change(state,"['CAP 0.0']*2 and len(rows('FIVE_OFFICIAL'))==2","['CAP 0.0']*4 and len(rows('FIVE_OFFICIAL'))==4")
    change(state,"a,b=rows('CONTINUE')","a,b,c,d=rows('CONTINUE')\n    assert a==c==d")
    change(state,'range(2)','range(4)',3)
    change(state,'    assert len(records)==2*len(due)','    assert len(records)==4*len(due)')
    change(state,'    previous=[4096,4096]','    previous=[4096]*4')
    change(state,'        a,b=sorted(r for r in records if int(r[2])==t)',"""        a,b,c,d=sorted(r for r in records if int(r[2])==t)
        assert [c[1],d[1]]==['2','3']
        assert all(len(r)==7 and r[3:5]==a[3:5] and r[6:]==a[6:] for r in (c,d))""")
    change(state,'offsets=[int(a[5]),int(b[5])]','offsets=[int(r[5]) for r in (a,b,c,d)]')
    change(state,"len(rows('POOL_UPDATE'))==2*seen","len(rows('POOL_UPDATE'))==4*seen")
    change(state,"first[0][0]!=first[1][0] and len(rows('GROW_FIRST'))==len(rows('GROW_TABLE'))==2",
                 "len({z[0] for z in first})==4 and len(rows('GROW_FIRST'))==len(rows('GROW_TABLE'))==4")
    change(state,'    summary=None','    from quad_check import inspect\n    four=inspect(lines,seen,lr,rates)\n    summary=None')
    change(state,'ticks*8192','ticks*16384')
    change(state,'return dict(stem=tag','return dict(quad=four,stem=tag')

    file='light_report.py'
    change(file,'STEPS=2*N*32','STEPS=4*N*32')
    change(file,'    count=8388739072+STEPS*updates',"""    assert updates>=19000
    count=13369475072+STEPS*(updates-19000)""")
    file='more_transfer.py'
    change(file,"'reach76'","'quad76'")
    change(file,'a,b=[Path(x.split()[1])','a,b,c,d=[Path(x.split()[1])')
    change(file,'assert a==b and digest(a)','assert a==b==c==d and digest(a)')

    file='more_audit.py'
    change(file,'start,other=[Path','start,other,c,d=[Path')
    change(file,'assert start==other and digest(start)','assert start==other==c==d and digest(start)')
    change(file,'    return data','    from quad_check import align\n    data["restart"]=align(data)\n    return data')
    change('global_audit.py',"bank['materials'][rank]","bank['materials'][rank%2]")
    file='flow_proof.py'
    change(file,'    for j in range(2):','    for j in range(4):')
    change(file,'    offsets=[[],[]]','    offsets=[[] for _ in range(4)]')
    change(file,'        for k in range(2):','        for k in range(4):',2)
    change(file,'    meta=[[],[]]',"""    paths=[s for s in lines if s.startswith('FLOW_PATHS ')]
    assert len(paths)==2*limit and all(x.split()[1] in ('0','1') for x in paths)
    meta=[[],[]]""")
    file='global_replay.py'
    change(file,"    if series is not None:\n        if 'history' in series:",
           """    recorded=series is not None and series['seeds'].index(d['seed'])<2
    if recorded:
        if 'history' in series:""")
    change(file,'        if series is not None:\n            match.compare','        if recorded:\n            match.compare')
    change(file,'    if series is not None:\n        match.finish()','    if recorded:\n        match.finish()')
    for k,v in data.items():
        ast.parse(v,filename=k)
    return {k:v.encode() for k,v in data.items()}


def build(dest,pin,create):
    body=files(pin)
    if create:
        dest.mkdir()
        for name,raw in body.items():
            with (dest/name).open('xb') as f:
                f.write(raw)
    assert {p.name:p.read_bytes() for p in dest.iterdir() if p.is_file()}==body
    assert not any(p.is_dir() and p.name!='__pycache__' for p in dest.iterdir())
    return {k:sha256(v).hexdigest() for k,v in body.items()}


if __name__=='__main__':
    assert len(sys.argv)==4 and sys.argv[-1] in ('check','create')
    print(json.dumps(build(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]=='create'),indent=2))
