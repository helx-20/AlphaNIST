"""Read-only action comparisons at five fixed ages. No reward, success score or evaluation pair used for fitting."""
from pathlib import Path
import json,sys
import torch
import numpy as np
from hundred_distance import distance
from hundred_panel import BASE,CODES,baseline,at,digest,report
from hundred_scale import BASE as INPUTS, STD
from actor_audit import inputs,network
from guard import limits
from noise_cross import behavior
from state_risk import load

AGES=(84,88,92,96,100)
SETS=('uniform','before_safety')


def analyze(root,end):
    assert end in AGES[1:]
    torch.manual_seed(103105)
    obs,sets,refs=inputs(root,INPUTS)
    assert [len(obs[sets[k]]) for k in SETS]==[9600,901]
    net=network(obs)
    b=limits('cpu',.9).double().numpy()
    assert b.shape==(7,)
    records={}
    tables={}
    history={}
    pinned={}
    def read(name,alias,lib,ref,age):
        path,run=lib.source(root,alias)
        assert digest(path)==run['sha']==ref['sha'] and run['age']==ref['age']==age*1000
        a=load(path)
        assert a['iter']==age*1000
        policy=a['actor_state_dict']
        s=policy[STD].double().numpy()
        assert s.shape==(8,) and np.isfinite(s).all() and (s>0).all()
        data={}
        means={}
        with torch.inference_mode():
            for k in SETS:
                data[k],mu=behavior(net,obs[sets[k]],policy)
                assert data[k]['std']==s.tolist()
                means[k]=mu.double().numpy()
        records[name]=dict(age=age,checkpoint=run['sha'],label=alias,std=s.tolist(),probes=data)
        history[name]=(means,s)
    def compare(new,old):
        x,s=history[new]
        y,t=history[old]
        return {k:distance(x[k],s,y[k],t,history['S'][1],b) for k in SETS}
    for a in AGES[1:]:
        if a>end:
            break
        f=f'hundredPoint{a}.json'
        data=report(f)
        pinned[f]=digest(Path(f))
        assert data['at']==a*1000 and data['order']==[BASE]+[at(a,m)[0] for m in CODES]
        if a==88:
            read('S',BASE,baseline,data['training'][BASE],84)
        assert data['training'][BASE]['sha']==records['S']['checkpoint']
        tables[str(a)]=res={}
        for m in CODES:
            label,lib=at(a,m)
            name=m+str(a)
            read(name,label,lib,data['training'][label],a)
            res[m+'_S']=compare(name,'S')
            res[m+'_previous']=compare(name,'S' if a==88 else m+str(a-4))
        for left,right in (('M','P'),('MR','P'),('MR','M')):
            res[left+'_'+right]=compare(left+str(a),right+str(a))
    assert len(records)==1+3*len(tables)==len({z['checkpoint'] for z in records.values()})
    return dict(end=end,inputs=refs,groups=dict(uniform=9600,before_safety=901),limits=b.tolist(),
                panels=pinned,models=records,distance=tables)


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(analyze(Path(sys.argv[1]),int(sys.argv[2])),sort_keys=True,allow_nan=False))
