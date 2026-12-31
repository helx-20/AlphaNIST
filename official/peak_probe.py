"""Separate conditional peak readout quality from the information present in fixed representations."""
from pathlib import Path
import sys,json
from copy import deepcopy
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from peak_refresh import ARMS,network,read,RISK,BASE,FIRST,signature,digest
from critical_coverage import top,restore,groupmean,value,predict
from peak_head import linear,design,hidden,PENALTY,key
from peak_swaps import auc
from rapid_stats import paired

ORDER=('prior','base','dense','joint')
TARGETS=('peak','failure')
SOURCE='6ac8155e8edc43c7b8ba8b1e712a89490feb61958cd292010d95a908e84004de'
DAY=126003


def learn(net,x,y,h):
    # Both readouts use the same basis and zero-logit offset.
    assert len(x)==len(y)==len(h)==FIRST
    v,_=hidden(net,x)
    sd,mu=torch.std_mean(v,dim=0,correction=0)
    sd=sd.clamp_min(.01)
    b=design(v,mu,sd)
    good=(y==0)
    assert good.sum()==203367 and h[good].sum()==5874 and (~good).sum()==1433
    w={}
    receipt={}
    for name,mask,t in [('peak',good,h),('failure',np.ones_like(good),~good)]:
        p=b[mask].contiguous()
        z=torch.zeros((len(p),2),dtype=torch.float64)
        w[name],r=linear(p,z,torch.tensor(t[mask],dtype=torch.long))
        receipt[name]=dict(**r,weight=key(w[name]))
    return (mu,sd,w),receipt


@torch.no_grad()
def estimate(net,layer,x):
    mu,sd,w=layer
    b=design(hidden(net,x)[0],mu,sd)
    return {k:(b@w[k])[:,0].sigmoid().numpy() for k in TARGETS}


@torch.no_grad()
def check(nets,layers,extra,x,y,h,unit,g,old,seed):
    good=y==0
    full=np.ones(len(good),dtype=bool)
    assert not np.isnan(x.numpy()).any() and len(h)==len(y)==len(x)
    scores={k:estimate(nets[k],layers[k],x) for k in ORDER}
    # Recover official ranks before comparing the new probes.
    j=nets['joint']
    logits=predict(j,x)
    hs=[]
    for v in x.split(8192):
        z=j.layers[:4](((v-j.mu)/j.sd).clamp(-10.,10.))
        hs.append((z@extra[:-1]+extra[-1]).sigmoid())
    scores['current']=dict(peak=torch.cat(hs).double().numpy(),failure=logits.softmax(1)[:,1:].double().sum(1).numpy())
    base=groupmean(predict(nets['base'],x).softmax(1)[:,1:].double().sum(1).numpy(),unit)
    sub={}
    picks={}
    for a in (*ORDER,'current'):
        sub[a]={}
        for k,truth,valid in [('peak',h,good),('failure',~good,full)]:
            score=groupmean(scores[a][k],unit)
            take=np.zeros(len(score))
            take[valid]=top(score[valid],g[valid])
            picks[a,k]=take
            assert np.isclose(take.sum(),.1*valid.sum())
            v=np.clip(score[valid],1e-10,1-1.e-10)
            loss=-np.where(truth[valid],np.log(v),np.log1p(-v))
            sub[a][k]=dict(n=valid.sum(),places=take.sum(),events=truth[valid].sum(),hits=take@truth,
                           auc=auc(score,truth,g,valid),predicted=v.mean(),loss=loss.mean())
    np.testing.assert_allclose([sub['current']['peak']['hits'],sub['current']['failure']['hits']],
                    [old['methods']['aux']['peak_success_hits'],old['methods']['joint']['table']['failure']])
    np.testing.assert_allclose([sub['current']['peak']['auc'],sub['current']['failure']['auc']],
                    [old['methods']['aux']['peak_auc'],old['methods']['joint']['failure_auc']])
    # Same primary score and the same observations, change only the reading of the transient peak.
    u=scores['current']['failure']
    union=u+(1.-u)*scores['joint']['peak']
    t=top(groupmean(union,unit),g)
    v=picks['current','failure']
    mix={m:dict(total=t@mask,enter=np.maximum(t-v,0.)@mask,leave=np.maximum(v-t,0.)@mask)
         for m,mask in [('official',~good),('successful_peak',good&h)]}
    contrast={}
    for a,b in [('joint','current'),('joint','base'),('dense','base'),('base','prior')]:
        for k,z in [('peak',good&h),('failure',~good)]:
            contrast[a+'_'+b+'_'+k]=(picks[a,k]-picks[b,k])*z
    contrast['mix_failure']=(t-v)*(~good)
    contrast['mix_peak']=(t-v)*(good&h)
    meta,limits=paired(np.column_stack(list(contrast.values())),unit,g,seed,10000)
    assert len(contrast)==len(limits)==10
    assert np.isclose(top(base,g)@(~good),old['methods']['base']['table']['failure'])
    return dict(rows=sub,mix=mix,meta=meta,intervals=dict(zip(contrast,limits,strict=True)))


def run(root):
    file=BASE/'peakChanges126.json'
    assert digest(file)==SOURCE
    result=json.loads(file.read_bytes())
    assert digest(BASE/'peakRefreshCheck125.json')==result['source']
    check0=json.loads((BASE/'peakRefreshCheck125.json').read_bytes())
    assert digest(BASE/'peakRefresh125.json')==check0['fit']
    r=json.loads((BASE/'peakRefresh125.json').read_bytes())
    assert digest(BASE/'peakAudit125formal.json')==r['source']
    a=json.loads((BASE/'peakAudit125formal.json').read_bytes())
    v=root/'peak125'/('refresh'+r['version']+'.npz')
    assert r['sha']==digest(v)==result['weights']
    x,c,h0=read(root,'formal',a['version'],a['gpu'])
    assert a==h0 and key(x[:FIRST])==r['x']
    start,sha=network(root,100)
    assert sha==RISK==r['prior'] and signature(start.state_dict())==r['base']
    nets={'prior':start.eval()}
    with np.load(v,allow_pickle=False) as z:
        for k in ARMS:
            net=deepcopy(start)
            net.load_state_dict({a:torch.from_numpy(z[k+'.'+a]) for a in start.state_dict()})
            assert signature(net.state_dict())==r['trained'][k]
            nets[k]=net.eval()
        e=torch.from_numpy(z['extra'])
    layers={}
    logs={}
    assert tuple(nets)==ORDER and PENALTY==1.e-4
    for k,net in nets.items():
        layers[k],logs[k]=learn(net,x[:FIRST],c['y'][:FIRST],c['any'][:FIRST])
        print(k,logs[k]['peak']['iterations'],logs[k]['failure']['iterations'],file=sys.stderr,flush=True)
    a=check(nets,layers,e,x[FIRST:],c['y'][FIRST:],c['any'][FIRST:],np.arange(40960),c['task'][FIRST:],result['primary'],DAY)
    p,x,other=restore(root)
    assert check0['other']==other
    b=check(nets,layers,e,x,p['code'],p['peak']>50,p['unit'],5*p['bank']+p['task'],result['transfer'],DAY+1)
    assert a['meta']['units']==40960 and b['meta']['units']==37530
    return value(dict(source=SOURCE,script=digest(Path(__file__)),fit=logs,penalty=PENALTY,
                      primary=a,transfer=b,helper=digest(BASE/'peak_head.py')))


if __name__=='__main__':
    torch.set_num_threads(3)
    with threadpool_limits(limits=3):
        print(json.dumps(run(Path(sys.argv[1])),sort_keys=True,allow_nan=False))
