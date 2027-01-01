"""Double the original 113k continuation's fresh pool. Give every row either two or three visits."""
import sys, json
from pathlib import Path
import torch
from clean_high import ORIGIN, PARENTS, sealed, write, source

ROOT='945ffbe1a2f774af8d4ee155b7adc46c5d916c39eb9b28b5ba3f97c0c42edec2'
AUDIT='4a44908d0c8737e30a025829978519d7ec96f77b4f60f3f8ee52cbd49a193b3c'
NAME='gdu'


def config(w,info):
    assert info==PARENTS[1] and (info['seed'],info['time'])==(96,113000)
    name=NAME
    method='rows'
    base=sealed(w/'clean130gdb','version.sha',ROOT)
    tests=sealed(w/'preflight155mr4kr','files.sha',AUDIT)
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
                      ('S80U',f'S{seed}U',3),
                      ("'80'",repr(str(seed)),3),("'81'",repr(str(seed+1)),2),
                      ('assert 0<u<=4000',f"assert u in (8,2000) and ver=='{name}' and m=='{method}'",1)]:
        edit(tests,r,old,str(new),n)
    for old,new,n in [('80+j',str(seed)+'+j',4),('range(80,80+R)',f'range({seed},{seed}+R)',2)]:
        edit(tests,r,old,new,n)
    for a,b in [('S80U',f'S{seed}U'),("'80'",repr(str(seed))),('84000',str(start)),
                ('assert 0<cut<=n<=4000',f"assert 0<cut<=n and n in (8,2000) and method=='{method}' and v=='{name}'")]:
        edit(tests,'clean_snapshot.py',a,b)
    # Four replicas of the original sampler. The material table on rank j repeats j mod 2.
    # Draw visit counts with a generator separate from the random order of the rows.
    edit(base,'core/global_draw.py','    count=quota(value,d)',
         """    assert ranks==4 and d==8
    count=torch.randperm(N,device=w.device,generator=drawer.gen)%2+2""")
    # The equal-allocation certificate uses unit costs. Report gradient energies separately.
    edit(base,'core/global_quota.py','price=check_optimal(v,count)',
         'price=check_optimal(torch.ones_like(v),count)')
    edit(tests,'global_reconcile.py','    assert (m[:,11]<=m[:,12]*(1+1.e-12)+1.e-290).all()',
         """    assert ranks==4 and (h[:,1:3]==N//2).all() and (h[:,0]==0).all() and (h[:,3:]==0).all()
    torch.testing.assert_close(m[:,11:13],torch.full_like(m[:,11:13],1./6.),rtol=1.e-13,atol=0.)""")
    for table in (base,tests):
        for f,body in table.items():
            if f.endswith('.py'):
                compile(body,f,'exec')
    return base,tests,name


def main(w,root,build):
    torch.set_num_threads(1)
    info=PARENTS[1]
    parent=source(root,info)
    assert parent['iteration']==113000 and parent['adam']==2260020
    d,m,name=config(w,info)
    d['parent.json']=json.dumps(parent,sort_keys=True)+'\n'
    dst=w/('clean130'+name)
    qa=w/('preflight155'+name)
    if build:
        sig=write(dst,d,'version.sha')
        v=write(qa,m,'files.sha')
        print('EVEN',name,sig,v)
    else:
        print('CHECK',name,len(d),len(m))


if __name__=='__main__':
    assert len(sys.argv)==4 and sys.argv[3] in ('check','build')
    main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]=='build')
