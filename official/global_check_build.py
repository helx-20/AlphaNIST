"""Produce rank-aware readers from the pinned two-rank preflight and full audit readers."""
from pathlib import Path
from hashlib import sha256
import sys


def build(src,dest,r):
    assert r in (2,4)
    dest.mkdir()
    def read(name,h):
        p=src/name
        assert sha256(p.read_bytes()).hexdigest()==h
        return p.read_text()
    def sub(txt,old,new):
        assert txt.count(old)==1,old
        return txt.replace(old,new)
    s=read('clean_review.py','96bda260ff5d72bc62a2c9923d7b5922355b46eada964353f57038f65279096b')
    k=read('clean_snapshot.py','b6d07d5de839b7dac442778b8a23c151577c7def370b7c156a5b5503b351876c')
    s=s[:s.index('def failures(')]+'from global_reconcile import failures,measures,totals\n\n\n'+s[s.index('def checkpoint('):]
    for old,new in [
        ('    assert host[0]==tag and host[3:]==[LAB,version] and int(host[2])==int(host[1])+1',
          """    assert re.fullmatch(r'Clean(Rows|Both)g'+('d' if R==4 else 's')+r'[a-z]GrowplainS80U'+str(u),tag)
    assert host[0]==tag and host[1:-2]==[str(int(host[1])+j) for j in range(R)] and host[-2:]==[LAB,version]
    mats=fields(log,'GLOBAL_MATERIAL')
    assert len(mats)==R
    for j in range(R):
        a,=[x for x in mats if x[0]==str(80+j)]
        b,=[x for x in fields(log,'POOL_START') if x[0]==str(80+j)]
        assert a[1:]==[str(66+j%2),b[2]]
        if j>=2:assert [str(80+j-2),*a[1:]] in mats
    assert len({x[-1] for x in mats})==2"""),
        ("[['4096','384','262144']]*2","[['4096','384','262144']]*R"),
        ('len(fields(log,k))==2,k','len(fields(log,k))==R,k'),
        ('len(fields(log,key))==2,key','len(fields(log,key))==R,key'),
        ("len(updates)==cut*2 and len(fields(log,'GROW_ACTION'))==64","len(updates)==cut*R and len(fields(log,'GROW_ACTION'))==T*R"),
        ("for seed in ('80','81'):","for seed in map(str,range(80,80+R)):"),
        ("    return data\n","""    assert all(len({d[k] for d in data.values()})==1 for k in ('lr_sha','table','weight'))
    assert all(len({d[k] for d in data.values()})==R for k in ('initial_rng','rng','actions'))
    assert len({d['first'][0] for d in data.values()})==R
    return data
"""),
        ('16515203072+u*2*N','16515203072+u*R*N'),
        ('steps=u*2*N','steps=u*R*N'),
        ('for seed in (80,81):','for seed in range(80,80+R):'),
        ('failures(cov,z,u,actual)','failures(cov,z,u,R)'),
        ("mm.append(measures(item('four'),cov,u,actual))","mm.append(measures(item('global'),cov,u,R))"),
        ("report['conditional']=totals(mm,actual)","""report['conditional']=totals(mm)
    global_rows=fields(log,'CLEAN_GLOBAL')
    assert len(global_rows)==R*(1+u//50)
    for j in range(R):
        lines=[x for x in global_rows if x[0]==str(910080+j)]
        assert [int(x[1]) for x in lines]==[1,*range(50,u+1,50)]
        assert all(x[2:4]==[str(R),str(65536//R)] for x in lines)
    assert sum(report['conditional']['failures'])==sum(v['counts'][2] for v in report['seeds'].values())"""),
        ('T=32',f'R={r}\nT=32'),
    ]:
        s=sub(s,old,new)
    k=sub(k,'steps=2*N*cut',f'steps={r}*N*cut')
    for name,txt in (('clean_review.py',s),('clean_snapshot.py',k),
            ('global_reconcile.py',Path(__file__).with_name('global_reconcile.py').read_text())):
        compile(txt,name,'exec')
        (dest/name).write_text(txt)


if __name__=='__main__':
    build(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
