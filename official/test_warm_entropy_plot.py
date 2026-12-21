"""Checks for paired entropy readouts. Fixtures do not contain experiment results."""
import numpy as np

from five import TASKS
from warm_entropy_plot import series


def fixture():
    runs={}
    m={'start':dict(telemetry=dict(arm_std=.5))}
    for name,sd,a,b in [('warm',.035,3720,2700),('zero',-.004,4010,3920)]:
        steps=26214400
        windows=[dict(steps=steps,timeout=10+35*i) for i in range(1,11)]
        if name=='zero':
            windows=[dict(steps=steps,timeout=80-5*i) for i in range(1,11)]
        trace=[dict(update=100*i,arm_std=.5+sd*i,actions=steps) for i in range(1,11)]
        policy=dict(arm_std=trace[-1]['arm_std'],sha=name)
        runs[name]=dict(trace=trace,points=[policy],outcomes={'windows':windows,
            'all':dict(timeout=sum(v['timeout'] for v in windows))})
        by=[a,a-180,a+35,a-55,b]
        m[name]=dict(success=sum(by),by_task=by,telemetry=policy,
                     safety=[27]*5,timeout=[4096-27-n for n in by])
    gap={}
    for k,i in zip(['macro',*TASKS],range(-1,5),strict=True):
        diff=np.subtract(m['zero']['by_task'],m['warm']['by_task'])*100./4096
        pp=diff.mean() if i<0 else diff[i]
        gap[k]=dict(pp=pp,interval=[pp-1.2,pp+1.5])
    return dict(tasks=list(TASKS),training=dict(parameters=dict(warm=.006,zero=0.),
                production_steps=262144000,runs=runs),models=m,paired=dict(zero_minus_warm=gap))


def check():
    data=fixture()
    out,g=series(data)
    assert out['warm'][0][0]==.5 and len(out['zero'][0])==11
    assert g.shape==(6,3) and abs(g[0,0]-g[1:,0].mean())<1.e-10
    assert out['zero'][1][-1]==30*10000/26214400
    for field in ['constant','monitor','rate','pair','outcome','model']:
        d=fixture()
        if field=='constant':
            d['training']['parameters']['warm']=0
        if field=='monitor':
            d['training']['runs']['warm']['trace'][-1]['update']-=1
        if field=='rate':
            d['training']['runs']['zero']['outcomes']['windows'][0]['timeout']+=1
        if field=='pair':
            d['paired']['zero_minus_warm']['rj45']['pp']+=1
        if field=='outcome':
            d['models']['zero']['success']+=1
        if field=='model':
            d['models']['zero']['telemetry']['sha']='warm'
        try:
            series(d)
        except AssertionError:
            continue
        raise AssertionError(field)
    print('WARM_ENTROPY_PLOT_OK')


if __name__=='__main__':
    check()
