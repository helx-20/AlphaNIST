"""Root-level failure concentration, after all paths of one start have been merged."""
from pathlib import Path
from hashlib import sha256
from math import sqrt, isfinite, isclose
import json,sys

PINS={
    'sprintLedgerS74U4000.json':'46f552993fd6ba75e21e2487992975bca1d56415d2ae4825324cf7c30f0dd115',
    'sprintLedgerS76U4000.json':'e26020a371a12d4c341d832247c3808560a7daeeb7ab3b295f7abb502f6b8d1b',
    'fixedLedgerS74U4000.json':'af70f791a4a781be0721c2e99462d746af2dad546c7ee1c9eb3b057c55ed4d15',
    'fixedLedgerS76U4000.json':'7526acd7dbcf70a80d8633ab31b56a14711926510c78ce0df62d09a6d820dc78'}
NAMES=('大齿轮','16 毫米插销','12 毫米插销','8 毫米插杆','RJ45')
METHODS=('plain','sprint','fixedplain','fixedfork')
NUM=('roots','split','raw','opposite','both','actual_copy')
FIELDS=NUM+('mass','once','twice','opposite_w2','base','extra')


def same(a,b):
    assert isclose(a,b,rel_tol=2.e-10,abs_tol=1.e-9),(a,b)


def add(rows):
    assert rows
    return {k:sum(row[k] for row in rows) for k in FIELDS}


def measure(a):
    assert all(isfinite(a[k]) and a[k]>=0 for k in FIELDS)
    assert all(type(a[k]) is int for k in NUM)
    n=a['roots']
    f=a['raw']-a['both']
    s,q=a['mass'],a['twice']
    t=a['base']+a['extra']
    assert t==round(t) and n>0 and n<=t<=350*(n+a['split'])
    assert a['split']<=n and a['opposite']+a['both']<=a['split']
    assert a['opposite']+a['both']<=f<=n-a['split']+a['opposite']+a['both']
    same(q+.25*a['opposite_w2'],a['once'])
    assert (f>0)==(s>0)==(q>0)
    if not a['split']:
        assert a['extra']==a['actual_copy']==0
    avg=t/n
    mu=s/n
    r=f/n
    y=s/f if f else 0.
    ess=s*s/q if f else 0.
    assert ess<=f+1.e-6
    # Center conditional on positive Y and separately on the mass at zero.
    spread=q/n-r*y*y
    zeros=r*(1-r)*y*y
    var=q/n-mu*mu
    same(spread+zeros,var)
    assert min(spread,zeros,var)>-1.e-12
    if f:
        same(ess/t,mu*mu/(avg*q/n))
        same(ess/f,1/(1+spread/(r*y*y)))
    return dict(**add([a]),fail_roots=f,steps=int(t),C=avg,mu=mu,frequency=r,
                positive_mean=y if f else None,cv=sqrt(max(0.,f/ess-1.)) if f else None,
                ess=ess,fraction=ess/f if f else None,
                per10k=10000*ess/t,observed10k=10000*f/t,
                moment=avg*q/n,variance=avg*var,dispersion=avg*spread,
                occurrence=avg*zeros,share=spread/var if var>1.e-12 else None)


def decompose(allrow,bins):
    """Exact decomposition of positive-weight dispersion by a disjoint grouping."""
    for k,v in add(bins).items():
        same(v,allrow[k])
    scale=allrow['C']/allrow['roots']
    b=allrow['positive_mean']
    between=within=0.
    for v in bins:
        if not v['fail_roots']:
            continue
        between+=v['fail_roots']*(v['positive_mean']-b)**2
        within+=v['twice']-v['mass']*v['positive_mean']
    same(scale*(between+within),allrow['dispersion'])
    return dict(within=scale*within,between=scale*between)


def compare(a,b):
    # Multiplicative ESS per step = frequency per step times concentration.
    x,y=a['observed10k'],b['observed10k']
    r,s=a['fraction'],b['fraction']
    count=.5*(r+s)*(y-x)
    shape=.5*(x+y)*(s-r)
    diff=b['per10k']-a['per10k']
    same(count+shape,diff)
    return dict(frequency=count,concentration=shape,difference=diff)


def read(folder,method,first):
    assert method in METHODS and first in (74,76)
    fixed=method.startswith('fixed')
    name=('fixed' if fixed else 'sprint')+f'LedgerS{first}U4000.json'
    data=(folder/name).read_bytes()
    assert sha256(data).hexdigest()==PINS[name]
    z=json.loads(data)
    assert z['updates']==4000 and z['first' if fixed else 'seed']==first
    if fixed:
        assert z['maturity']==350 and tuple(z['tasks'])==NAMES
        g=z['arms'][method]
        s=g['mature']
    else:
        b=z['binary']
        assert b['margin']==350 and tuple(b['tasks'])==NAMES and b['updates']==4000
        g=b['groups'][method]
        s=g['all']
    assert len(g['tasks'])==5 and len(g['periods'])==4
    assert (s['split']>0)==(method in ('sprint','fixedfork'))
    for group in ('tasks','periods'):
        for k,v in add(g[group]).items():
            same(v,s[k])
    return g['tasks'],g['periods']


def run(folder):
    arms={}
    for k in METHODS:
        (x,u),(y,v)=[read(folder,k,j) for j in (74,76)]
        task=[measure(add([a,b])) for a,b in zip(x,y,strict=True)]
        windows=[measure(a) for a in u+v]
        total=measure(add(task))
        arms[k]=dict(total=total,tasks=task,windows=windows,
                     by_task=decompose(total,task),by_time=decompose(total,windows))
    pairs={}
    for a,b in ((0,1),(2,3),(0,2),(1,3)):
        left,right=METHODS[a],METHODS[b]
        pairs[f'{right}_minus_{left}']=compare(arms[left]['total'],arms[right]['total'])
    return dict(sources=PINS,margin=350,tasks=list(NAMES),arms=arms,contrasts=pairs)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=1,allow_nan=False))
