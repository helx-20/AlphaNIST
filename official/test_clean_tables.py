"""Check all five five-bank report layouts on synthetic outcomes, including ties and sign errors."""
import io
from copy import deepcopy
from contextlib import redirect_stdout
import numpy as np
import clean_tables as c
from clean_series import cell


def mock(kind):
    names,edges,ages,cuts=c.SPEC[kind]
    out=dict(part=kind,matched_initial=True,distinct=37529,stratum_slots=[1501]*24+[1505],
             repetitions=c.DRAWS,seed=c.SEED,screen=c.CERT,critical=2.774,
             items={},pairs={},files={},levels=['success','force','other_safety','timeout'])
    codes={}
    for at in ages:
        for i,name in enumerate(names):
            k=c.identity(kind,name,at)
            # Include a policy precisely at the threshold and a tie in the first two-point family.
            f=102+i*(1+ages.index(at))
            y=np.zeros(c.TRIALS,np.int64)
            y[3*i:3*i+f]=np.arange(f)%3+1
            codes[k]=y
            out['files'][k]=dict(counts=np.bincount(y).tolist(),fraction=(c.TRIALS-f)/c.TRIALS,
                                  source=[dict(mismatch=[]) for _ in range(5)],threshold=f<=102,checkpoint=k)
    for i,j in edges:
        key=names[i]+'_'+names[j]+'_'
        delta=[]
        for at,cut in zip(ages,cuts):
            a,b=[codes[c.identity(kind,names[k],at)] for k in (j,i)]
            z=cell(a,b)
            z['tasks']={t:cell(a[h::5],b[h::5]) for h,t in enumerate(c.TASKS)}
            out['pairs'][key+cut]=z
            delta.append(int((b==0).sum())-int((a==0).sum()))
        if len(ages)>1:
            delta.extend([(delta[0]+delta[1])/2,delta[1]-delta[0]])
        for cut,n in zip(cuts,delta,strict=True):
            pp=n*100/c.TRIALS
            se=0. if len(out['items'])==0 else .00041
            error=out['critical']*se
            ci=[pp-error,pp+error] if se else None
            out['items'][key+cut]=dict(pp=pp,se=se,joint=ci,direction='negative' if se and ci[1]<0 else 'unresolved')
    out['estimable']=len(out['items'])-1
    return out


def test():
    num=0
    for kind in c.SPEC:
        x=mock(kind)
        c.audit(kind,x)
        with redirect_stdout(io.StringIO()) as stream:
            c.show(kind,{1:x,.5 if kind=='f' else .6:x})
        text=stream.getvalue()
        assert text.count('不可估')==2 and text.count('95% 同时区间')==2 and text.count('102,400')>=1
        assert text.count('逐任务对照')==2
        a=next(iter(x['pairs']))
        b=next(iter(x['files']))
        i=list(x['items'])[-1]
        bad=[('matched_initial',),('distinct',),('items',i,'pp'),('items',i,'joint',1),
             ('pairs',a,'saved'),('pairs',a,'tasks',c.TASKS[0],'lost'),('files',b,'threshold'),
             ('files',b,'counts',1),('files',b,'source',2,'mismatch'),('pairs',a,'matrix',1,0)]
        for path in bad:
            z=deepcopy(x)
            view=z
            for k in path[:-1]:
                view=view[k]
            key=path[-1]
            val=view[key]
            view[key]=not val if type(val)==bool else [9] if isinstance(val,list) else val+1
            try:c.audit(kind,z)
            except AssertionError:num+=1
            else:raise AssertionError(path)
    print('Checked five reports and',num,'mutations')


if __name__=='__main__':
    test()
