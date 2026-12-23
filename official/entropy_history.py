"""Historical warning only. The two schedules differ in restart, seeds and entropy."""
import json
from pathlib import Path
import sys

import torch

from actor_audit import inputs,network,inference
from entropy_drift import exceed
from five_banks import BANKS,BASE,OLD
from guard import limits
from joint_compare import verified
from light_report import checkpoint
from long_suite import PLAIN,PLAIN_PROOF
from search_scoring import audit
from state_risk import digest,load


def run(root):
    torch.manual_seed(75156)
    obs,groups,sources=inputs(root,BASE)
    uniform=groups['uniform']
    net=network(obs)
    bound=limits('cpu',.9).double()
    folder=root/'validation8741'
    assert digest(folder/'bank.pt')==BANKS[8741] and int(uniform.sum())==9600
    old=Path(__file__).with_name('longCurve.json')
    curve=json.loads(old.read_bytes())
    assert curve['bank']==BANKS[8741]
    p=Path(PLAIN+'.json')
    assert digest(p)==PLAIN_PROOF
    plain=json.loads(p.read_bytes())
    assert plain['entropy']==plain['solver_faults']==0 and plain['start']==OLD
    assert plain['log']==digest(p.with_suffix('.log'))
    initial=None
    arms={}
    for arm in ('off_restart','on_continuous'):
        series=[]
        first=None
        for k in range(1,7):
            it=53000+1000*k
            on=arm=='on_continuous'
            stem='LongControlStableA' if on else (PLAIN if k>1 else 'SearchOrdinaryS66U1000')
            path=verified(Path(stem+'.log'),it,offset=1000 if stem==PLAIN else 0)
            info=checkpoint(path,it-53000,.006 if on else 0.)
            key=f'{stem}-{it}'
            record,_,_=audit(folder,8741,{key:(key,path)})
            detail=record.pop('models')[key]
            if initial is None:
                initial=record
            assert initial==record
            if on:
                ref=curve['models']['control'+str(k)]
                assert info==ref['telemetry'] and key==ref['key']
                assert all(detail[v]==ref[v] for v in ('safety','timeout','by_task','record','success'))
            else:
                assert info['sha']==(OLD if k==1 else plain['trace'][(k-1)*5-1]['sha'])
            mu,std=inference(net,obs,load(path)['actor_state_dict'])
            mu=mu[uniform]
            assert info['std']==std.tolist()
            if first is None:
                first=mu,std
            q=exceed(mu,std,bound)
            p00,p01,p10,p11=[exceed(m,s,bound)['probability'][6]
                             for m in (first[0],mu) for s in (first[1],std)]
            actor=.5*((p11-p01)+(p10-p00))
            scale=.5*((p11-p10)+(p01-p00))
            assert abs(p11-p00-actor-scale)<1.e-12
            series.append(dict(at=it,model=info['sha'],record=detail['record'],success=detail['success'],
                               by100=sum(detail['completed_by']['100']),timeout=sum(detail['timeout']),
                               safety=sum(detail['safety']),std=std.tolist(),j7_bound=float(bound[6]),
                               mean_high=q['positive'][6],mean_low=q['negative'][6],
                               initial_actor_initial_std=p00,initial_actor_current_std=p01,
                               current_actor_initial_std=p10,current_actor_current_std=p11,
                               actor_component=actor,scale_component=scale))
        arms[arm]=series
    return dict(sources=sources,n=int(uniform.sum()),archive=digest(old),plain=PLAIN_PROOF,
                trials=20480,initial=initial,arms=arms)


if __name__=='__main__':
    torch.set_num_threads(4)
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
