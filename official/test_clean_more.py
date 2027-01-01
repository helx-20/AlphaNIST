from copy import deepcopy
import numpy as np
from clean_more import HIGH,TYPES,check,summarize,RECIPES,ORIGIN,BANK,CERT,PROGRAM
from clean_series import aggregate
from clean_extend import STAGE,SCORE


def audit_stats():
    rng=np.random.default_rng(130148)
    for typ,(labels,edges,ages,cols) in TYPES.items():
        l=len(ages)
        parts=[(np.arange(n)%k,rng.integers(0,2,(n,l,len(labels)))) for n,k in ((7,4),(19,5),(33,11))]
        reps=252
        r=summarize(typ,parts,reps,734)
        simu=np.zeros((reps+1,l,len(labels)))
        draw=np.random.default_rng(734)
        for ids,a in parts:
            simu[0]+=a.mean(0)
            k=ids.max()+1
            for j,t in enumerate(draw.integers(0,k,size=(reps,k))):
                simu[j+1]+=np.concatenate([a[ids==u] for u in t]).mean(0)
        all_z=[]
        for i,j in edges:
            dif=(simu[:,:,i]-simu[:,:,j])*100/len(parts)
            series=[dif[:,0]] if l==1 else [*dif.T,dif.mean(1),dif[:,1]-dif[:,0]]
            for c,v in zip(cols,series,strict=True):
                u=r['items'][f'{labels[i]}_{labels[j]}_{c}']
                se=v[1:].std(ddof=1)
                assert abs(v[0]-u['pp'])<1.e-11 and abs(se-u['se'])<1.e-11
                all_z.append(abs(v[1:]-v[0])/se)
        crit=np.quantile(np.stack(all_z).max(0),.95,method='higher')
        assert abs(r['critical']-crit)<1.e-11
        assert r['estimable']==len(cols)*len(edges)
        # Full agreement of two collectors must leave the interval undefined.
        fixed=[(ids,x[:,:,:1].repeat(len(labels),axis=2)) for ids,x in parts]
        assert not summarize(typ,fixed,31,42)['estimable']
        if typ=='whole':
            # Reorder the controls to reproduce the first panel's K4-minus-one design.
            p=aggregate([(ids,x[:,:,[2,0,3,1]]) for ids,x in parts],reps,734)
            assert abs(r['critical']-p['critical'])<1.e-11


def mk(typ,i,age):
    v=tuple(PROGRAM)[i]
    old,m=PROGRAM[v]
    parent=dict(code=STAGE[old],run='Clean'+m.capitalize()+old+'GrowplainS80U2000',method=m,
                updates=2000,steps=524288000,parent=ORIGIN,bank=BANK,screen=CERT,
                score=SCORE if m=='both' else '-',sha_log='a'*64,sha_launch='b'*64,sha_out='c'*64,
                checkpoint=dict(iteration=86000,adam=1720020,sha='c'*64,tail=5,lr=.0001),
                streams={str(k):dict(lr_sha='0'*64,last_lr=.0001) for k in (80,81)},
                seeds={str(k):dict(mask_hits=0,counts=[262144000]) for k in (80,81)})
    if old in ('g','h'):parent['twenty']={}
    s=deepcopy(parent)
    s['checkpoint'].update(iteration=age,adam=20*(age+1),sha='d'*64,
                           tail=352 if typ!='follow' and age==TYPES[typ][2][0] else 5)
    if typ=='follow':
        s.update(code='e'*64,run='Clean'+m.capitalize()+v+'GrowplainS82U500',
                 parent='c'*64,updates=500,steps=131072000)
        for col in ('streams','seeds'):
            s[col]={str(k+2):a for k,a in ((int(j),b) for j,b in s[col].items())}
        return dict(receipt=s,manifest=s['code'],final=parent)
    if typ in HIGH:
        start,seed,actor,versions,recipes,_=HIGH[typ]
        method=('base','rows')[i]
        s.update(code=recipes[i],method=method,score='-',parent=actor,
                 run=f'Clean{method.capitalize()}{versions[i]}GrowplainS{seed}U2000',
                 updates=age-start,steps=262144*(age-start))
        for col in ('streams','seeds'):
            s[col]={str(seed+k):a for k,a in enumerate(s[col].values())}
        z=deepcopy(s)
        z.update(updates=2000,steps=524288000,conditional=dict(ranks=2,batch_rows=65536))
        z['checkpoint'].update(tail=5,iteration=start+2000,adam=20*(start+2001),sha=('d' if age==start+2000 else 'f')*64)
        return dict(receipt=s,final=z,manifest=s['code'])
    nr=2 if i==2 else 4
    s.update(code=RECIPES[i-2],method='rows',score='-',run='CleanRows'+('gsb' if nr==2 else 'gdb')+'GrowplainS80U2000',
             updates=age-84000,steps=(age-84000)*131072*nr)
    for k in range(80,80+nr):s['streams'][str(k)]=s['streams']['80'].copy()
    z=deepcopy(s)
    z.update(updates=2000,steps=2000*131072*nr,conditional=dict(ranks=nr,batch_rows=65536))
    z['checkpoint'].update(tail=5,iteration=86000,adam=1720020,sha='d'*64 if age==86000 else 'f'*64)
    return dict(receipt=s,final=z)


def test():
    audit_stats()
    bad=0
    for part,(names,edges,ages,labels) in TYPES.items():
        for age in ages:
            for i,name in enumerate(names):
                if part=='whole' and i<2:continue
                good=mk(part,i,age)
                assert check(part,name,age,good)=='d'*64
                for col in ['method','run','parent','bank','score','screen','updates','steps','code','sha_launch','streams','adam','iteration','sha','tail','lr']:
                    v=deepcopy(good)
                    s=v['receipt']
                    if col not in s:s=s['checkpoint']
                    s[col]=-1
                    try:check(part,name,age,v)
                    except (AssertionError,TypeError):bad+=1
                    else:raise AssertionError((part,name,age,col))
    assert bad==256
    for part in HIGH:
        labels,_,ages,_=TYPES[part]
        for age in ages:
            for i,name in enumerate(labels):
                example=mk(part,i,age)
                del example['receipt']['seeds']
                example['receipt']['leg']=2000
                assert check(part,name,age,example)=='d'*64
                for k in ('leg','mask','missing','stream','tail'):
                    change=deepcopy(example)
                    z=change['final']
                    seed=next(iter(z['seeds']))
                    if k=='leg':change['receipt']['leg']=1000
                    if k=='mask':z['seeds'][seed]['mask_hits']=1
                    if k=='missing':del z['seeds']
                    if k=='stream':z['streams'][seed]['last_lr']=0.
                    if k=='tail':z['checkpoint']['tail']=352
                    try:check(part,name,age,change)
                    except (AssertionError,KeyError):bad+=1
                    else:raise AssertionError((part,name,age,k))
    assert bad==296
    print('PASS: four families, same-slot evaluation and',bad,'receipt mutations')


if __name__=='__main__':
    test()
