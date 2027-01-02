"""Test the audit of derivative windows, weight identities and released scales."""
import io,contextlib,copy
import torch
import numpy as np
from beta_motion import U,LOW,OPEN,ZERO,BETA,BUILD,BASE,timeline,show
from beta_pressure import LABEL,WIDTH,RISK,generate
from balance_read import aggregate


def case(v):
    b=float(BETA[v])
    u=U[v]
    t=dict(run=f'CleanRows{v}GrowplainS96U{u}',age=113000,parent=BASE,version=BUILD[v],updates=u,
           sha_launch=v,screen='s',start=[.15]*8,series=[])
    if v not in OPEN:t['entropy']=b
    for j in range(1,u//200+1):
        t['series'].append(dict(iteration=113000+200*j,adam=2260020+4000*j,lr=2.e-5,sha=f'{j:064x}',sd=[.15+.002*j]*8))
    x=timeline(v,t,u)
    d=dict(run=t['run'],updates=u,steps=2*WIDTH*u,parent=BASE,bank='k',code=BUILD[v],method='rows',
           score='-' if v.startswith('fn') else RISK,screen='s',sha_launch=v,checkpoint=t['series'][-1],
           seeds={},streams={})
    for key in ('96','97'):
        d['streams'][key]=dict(table=key,first=[key],weight='a',initial_rng=key,rng=key+v,actions=key+v,noise=dict(multiplier=.4,samples=WIDTH,base4=.15,effective4=.06))
        k=256*(u-1)
        fork=dict(copies=k,neither_reset=0,both_reset=0,one_reset_only=k) if v.startswith('ff') else {}
        d['seeds'][key]=dict(fork=fork,counts=[u*WIDTH,0,0],by_task=[[u*WIDTH,0,0]],
                             failure_seen=0,failure_draws=0,failure_in_halves=0,unique_rows=u*WIDTH//2)
    w=dict(ideal_ratio=.35,weighted_ratio=.4,weighted_moment=4.,uniform_moment=10.,proposal_min_relative=.1,
           inverse_max_error=1.e-7,distinct_share=.5,realized_mass=1.,target_mass=1.)
    d['conditional']=dict(all=w,windows=[w]*(u//1000))
    if v not in OPEN:
        z=torch.ones((u,20,7,8),dtype=torch.float64)
        z[:,:,0]=z[:,:,2]=.003
        for j,row in enumerate(x[:-1]):
            z[j*200:(j+1)*200,:,5]=torch.from_numpy(row)
        d['pressure']=aggregate((z,z),b)
    return x,t,d


def test():
    torch.set_num_threads(1)
    x,t,d={},{},{}
    for v in LABEL:x[v],t[v],d[v]=case(v)
    with contextlib.redirect_stdout(io.StringIO()) as f:
        show(x,'all')
        generate(d,t,x)
    assert '+0.000600' in f.getvalue() and '60.000%' in f.getvalue()
    for v in OPEN+ZERO+LOW:
        for change in ({'parent':'bad'},{'age':114000},{'entropy':1.},{'version':'no'}):
            try:timeline(v,{**t[v],**change},U[v])
            except AssertionError:pass
            else:raise RuntimeError('version')
    for i in range(6):
        bad=copy.deepcopy(d)
        v=LOW[0]
        r=bad[v]['pressure']
        if i==0:r['windows'][0]['all']['policy'][0]+=1
        if i==1:r['whole']['first']['entropy'][3]+=.01
        if i==2:r['windows'].pop()
        if i==3:r['windows'][1]['scale_start'][2]+=.01
        if i==4:bad[v]['streams']['96']['first']=['other']
        if i==5:bad[v]['score']=RISK
        try:
            with contextlib.redirect_stdout(io.StringIO()):generate(bad,t,x)
        except AssertionError:pass
        else:raise RuntimeError('missed '+str(i))
    print('BETA_9_MOTION_OK')


if __name__=='__main__':test()
