"""Stub only future observations and run the same checks on the entire report path."""
import contextlib, io, json, copy
from pathlib import Path
import numpy as np
from summit_note import OLD, N, PLAN, SEEDS, PARENT, name, aligned, show

def fixture():
    old=json.loads(Path(__file__).with_name('stride97ppo97.json').read_text())
    c=old['totals'][OLD]
    x=np.stack([c['by_task'],c['safety'],np.zeros(5,int),c['timeout']],axis=1)
    rows={k:x.copy() for k in PLAN}
    for i,k in enumerate(PLAN):
        rows[k][0,0]+=i
        rows[k][0,1]-=i
    def diff(a,b):
        q=int(rows[a][0,0]-rows[b][0,0])
        return dict(gain=q+3,loss=3,net=q,bank_delta=[q,0,0,0,0],task_delta=[q,0,0,0,0])
    ds={}
    for at in PLAN[1:]:
        ages=[97,100,120] if at==120 else [97,at]
        d=dict(machine='original',tasks=old['tasks'],slots=37530,trials=N,prior='',manifest='',
               at=at*1000,order=list(map(name,ages)),pair=diff(at,97),training={},totals={},causes={},
               records=[dict(seed=s,models={},logs={}) for s in SEEDS])
        ds[at]=d
        for k in ages:
            n=name(k)
            mat=rows[k]
            sha=PARENT if k==97 else hex(k)[2:]*32
            s=int(mat[:,0].sum())
            d['causes'][n]=mat.tolist()
            d['totals'][n]=dict(sha=sha,success=s,macro=s/N,by_task=mat[:,0].tolist(),
                                safety=mat[:,1:3].sum(1).tolist(),timeout=mat[:,3].tolist())
            d['training'][n]=dict(age=k*1000,sha=sha,parent=PARENT,seeds=[86,87],entropy_on=1000*(k-97),
                                  entropy_off=0,total=dict(steps=262144000*(k-97)))
            for j,r in enumerate(d['records']):
                r['logs'][n]={'gpu':j%2}
                r['models'][n]={'sha':sha,'record':sha}
    z=dict(draws=5000,family=3,seed=138120,critical=2.,detail={},items={})
    ds[120]['endpoint']=z
    for a,b in ((100,97),(120,100),(120,97)):
        k=f'{a}_{b}'
        z['detail'][k]=p=diff(a,b)
        v=p['net']/1024
        z['items'][k]=dict(pp=v,se=.02,joint=[v-.04,v+.04])
    return ds


def test():
    ds=fixture()
    for k in PLAN[1:]:
        out=io.StringIO()
        with contextlib.redirect_stdout(out):
            show({a:d for a,d in ds.items() if a<=k})
        assert ('95% 同时区间' in out.getvalue())==(k==120)
    for path in (
        [100,'training',name(100),'parent'],
        [100,'training',name(100),'entropy_off'],
        [105,'pair','gain'],
        [110,'records',2,'logs',name(110),'gpu'],
        [110,'records',4,'models',OLD,'record'],
        [113,'causes',name(113),2,3],
        [113,'totals',name(113),'macro'],
        [115,'training',name(115),'total','steps'],
        [120,'endpoint','detail','120_100','net'],
        [120,'endpoint','items','120_97','joint',1],
        [120,'endpoint','seed'],
        [120,'causes',name(100),2,1],
        [120,'pair','task_delta',2]):
        changed=copy.deepcopy(ds)
        x=changed
        for j in path[:-1]:
            x=x[j]
        i=path[-1]
        x[i]=('b'*64 if isinstance(x[i],str) else x[i]+1)
        try:
            aligned(changed)
        except AssertionError:
            continue
        raise AssertionError(path)
    print('6 prefixes, 13 negative cases passed')


if __name__=='__main__':
    test()
