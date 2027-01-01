"""Rebuild the clean two-rank recipe on either complete, unscaled legacy checkpoint."""
from pathlib import Path
import hashlib,sys,json,re
import torch

ORIGIN='717eed02bbddefb080e384a385ffe933de99440543e45f0d3f15dca675290cfa'
PREV={'a':('503e1ebfd3f2cd65d581aa05384f671482bb9ed528a47bcd7b1fac685b72698a','b','e307a56a955b26d54881e809dc860ea6f18795739b6f00c19550e97a7b85cc55'),
      'gsa':('9ea03cdb7be49a44a48c99ab5af70130006e37456b4093ea470cca832a21755d','ar2','5b1b3e0a0e5e714dcc700eefb802e4b67276ca55392332ca1fe3e5e13de1fa60')}
PARENTS=[
    {
        "short": "f",
        "arm": "stepwise",
        "source": "StepwiseGrowplainS82U4000",
        "time": 92000,
        "updates": 4000,
        "seed": 84,
        "sha": "bf8e59b874a296db42d0d5fe58ce23b8156eb13caf738e09bd864475f988ff5c",
        "lr": 0.00003375000233063474,
        "obs": 18612355072,
        "ck": "work/jobs/StepwiseGrowplainS82U4000/logs/rsl_rl/nist/2026-12-30_06-14-32_five_4096_0/model_92000.pt",
        "stepsPer": 32,
        "watermark": 128346
    },
    {
        "short": "w",
        "arm": "bendw",
        "source": "BendwGrowplainS94U4000",
        "time": 113000,
        "updates": 1000,
        "seed": 96,
        "sha": "f8e2dbdf717b83c3d914daa2a2b1cc534670df9e1776dd260d346f1140b97fd5",
        "lr": 0.000015000001440057531,
        "obs": 24117379072,
        "ck": "work/jobs/BendwGrowplainS94U4000/logs/rsl_rl/nist/2027-01-01_07-48-04_five_4096_0/model_113000.pt",
        "stepsPer": 128,
        "watermark": 128384
    }
]


def digest(x):
    return hashlib.sha256(x).hexdigest()


def source(root,info):
    path=root/info['ck']
    assert path.is_file() and path.resolve()==path
    assert digest(path.read_bytes())==info['sha']
    log=root/'work/NIST-official'/(info['source']+'.log')
    prefix=f"VERIFIED {path} {info['stepsPer']*info['updates']} "
    marker,=[line for line in log.read_text().splitlines() if line.startswith(prefix)]
    assert int(marker.split()[-1])==info['watermark'] and info['stepsPer']*info['updates']==128000
    s=torch.load(path,map_location='cpu',weights_only=False)
    assert s['iter']==info['time'] and info['obs']==16515203072+262144*(info['time']-84000)
    for k in ('actor','critic'):
        a=s[k+'_state_dict']
        assert int(a['obs_normalizer.count'])==info['obs']
        assert all(torch.isfinite(x).all() for x in a.values())
    st=s['actor_state_dict']['distribution.std_param']
    assert st.shape==(8,) and (st>0).all()
    z=s['optimizer_state_dict']
    assert len(z['param_groups'])==1 and z['param_groups'][0]['lr']==info['lr']
    assert [int(r['step']) for r in z['state'].values()]==[20*(s['iter']+1)]*45
    return dict(iteration=s['iter'],sha=info['sha'],actor_std=st.tolist(),adam=20*(s['iter']+1),
                lr=info['lr'],count=info['obs'],last=int(marker.split()[-1]))


def sealed(folder,key,sha):
    raw=(folder/key).read_bytes()
    assert digest(raw)==sha
    d={}
    for r in raw.decode().splitlines():
        h,name=r.split()
        assert name not in d and '..' not in name and not name.startswith('/')
        b=(folder/name).read_bytes()
        assert digest(b)==h
        d[name]=b.decode()
    return d


def config(w,where,weighted,info):
    assert info in PARENTS
    prev='gsa' if weighted else 'a'
    method='rows' if weighted else 'base'
    name=('gs' if weighted else 'b')+info['short']
    src,audit,ref=PREV[prev]
    base=sealed(w/('clean130'+prev),'version.sha',src)
    tests=sealed(w/('preflight155'+audit),'files.sha',ref)
    tests.pop('test_clean_snapshot.py',None)
    def edit(d,f,x,y,n=1):
        assert d[f].count(x)==n,(f,x,n,d[f].count(x))
        d[f]=d[f].replace(x,y)
    start=info['time']
    seed=info['seed']
    actor=info['sha']
    lr=info['lr']
    adam=(start+1)*20
    base['core/clean_ancestor.py']=("import os\n"
        f"assert os.environ['CLEAN_METHOD']=='{method}' and os.environ['CLEAN_VERSION']=='{name}'\n"
        "assert os.environ['CLEAN_SCORE_SHA']=='-'\n"
        "PARENTS="+repr({'growplain':{'actor':actor,'lr':lr}})+'\n')
    for f in ('pool_runtime.py','pool_schedule.py','search_trial.py'):
        edit(base,'core/'+f,'from grow_source import PARENTS','from clean_ancestor import PARENTS')
    trial='core/search_trial.py'
    edit(base,trial,'self.first==80 and self.updates in (8,36,200,500,1000,2000,4000)',
         f'self.first=={seed} and self.updates in (8,2000)')
    edit(base,trial,'iteration==84001',f'iteration=={start+1}')
    for old,new,n in [('84000',start,1),('84001',start+1,1),('1680020',adam,2),('16515203072',info['obs'],2)]:
        edit(base,'core/pool_schedule.py',old,str(new),n)
    r='clean_review.py'
    for old,new,n in [(ORIGIN,actor,1),('84000',start,2),('84001',start+1,1),('1680020',adam,3),
                      ('16515203072',info['obs'],2),('5.0625003495952114e-05',str(lr),1),
                      ('S80U',f'S{seed}U',3 if weighted else 2),
                      ("'80'",repr(str(seed)),3 if weighted else 4),("'81'",repr(str(seed+1)),2 if weighted else 3),
                      ('assert 0<u<=4000',f"assert u in (8,2000) and ver=='{name}' and m=='{method}'",1)]:
        edit(tests,r,old,str(new),n)
    if weighted:
        for old,new,n in [('80+j',str(seed)+'+j',4),('range(80,80+R)',f'range({seed},{seed}+R)',2)]:
            edit(tests,r,old,new,n)
        # Only the order changes. Counts, per-appearance weights and the optimizer do not.
        base['core/prefix_order.py']=(where/'prefix_order.py').read_text()
        edit(base,'core/global_draw.py','from global_quota import layout,quota,weights,metrics',
             'from global_quota import quota,weights\nfrom prefix_order import layout,metrics')
    else:
        edit(tests,r,'(80,81)',f'({seed},{seed+1})')
    for a,b in [('S80U',f'S{seed}U'),("'80'",repr(str(seed))),('84000',str(start)),
                ('assert 0<cut<=n<=4000',f"assert 0<cut<=n and n in (8,2000) and method=='{method}' and v=='{name}'")]:
        edit(tests,'clean_snapshot.py',a,b)
    for table in (base,tests):
        for f,body in table.items():
            if f.endswith('.py'):compile(body,f,'exec')
    return base,tests,name


def write(folder,d,key):
    folder.mkdir()
    for k,b in d.items():
        f=folder/k
        f.parent.mkdir(exist_ok=True)
        with f.open('xb') as stream:
            stream.write(b.encode())
    raw=''.join(digest(d[k].encode())+'  '+k+'\n' for k in sorted(d)).encode()
    with (folder/key).open('xb') as s:s.write(raw)
    assert sealed(folder,key,digest(raw))==d
    return digest(raw)


def main(w,root,build):
    torch.set_num_threads(1)
    for info in PARENTS:
        r=source(root,info)
        print('PARENT',json.dumps(r,sort_keys=True))
        for weighted in (False,True):
            d,m,name=config(w,Path(__file__).parent,weighted,info)
            if build:
                d['parent.json']=json.dumps(r,sort_keys=True)+'\n'
                sig=write(w/('clean130'+name),d,'version.sha')
                v=write(w/('preflight155'+name),m,'files.sha')
                print('WARM',name,sig,v)
            else:
                print('PLAN',name,len(d),len(m))


if __name__=='__main__':
    assert len(sys.argv)==4 and sys.argv[3] in ('check','build')
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]=='build')
