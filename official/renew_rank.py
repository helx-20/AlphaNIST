"""Frozen GP72 scoring. Only the distribution of future initial states updates after 2k."""
import os
from pathlib import Path
import torch
from cycle_rule import TIMES,lengths
from fork_head import merit,load_frozen,representation


FIT='5406e5f6c51e495ad84f4f2f44bd293fb864b4ebdfaddc02a57ede61c95bf605'
CENTER='9c55b6ca729859b10dc0597165796f34fd5cbe1611cee9216b5f6c353f2103be'
HISTORY='54c4c339c75a06f5df4412478c61e025d7377406480b848444f830a98dc5b782'


def duration(tables,value,p,age):
    # Earliest center wins ties. Restrict allocation itself to the observed age range.
    result=lengths(tables[32],value,p)
    for t in TIMES[1:]:
        estimate=lengths(tables[t],value,p)
        result=torch.where(age>t-16,estimate,result)
    return result


def score(rule,params,tables,x,value,age,weight):
    assert rule in ('duration','head')
    assert value.shape==age.shape==weight.shape==(len(x),)
    f=representation(params['model'],x,value,age)
    p=f[:,258]
    if rule=='duration':
        pred=torch.stack((p*(1.-p),duration(tables,value,p,age)),1)
    else:
        from fork_head import predict_xy
        pred=predict_xy(params['params'],f)
    y=merit(pred,weight)
    torch._assert_async((torch.isfinite(y)&(y>=0)).all(),'non-finite rank')
    return y,p,pred


class Ranker:
    def __init__(self,rule,model,device):
        from more_plan import RECEIPT
        from run_event import event
        from state_risk import digest,load
        self.rule=rule
        self.params=load_frozen(os.environ['FORK_FILE'],FIT,device)
        file=Path(os.environ['CYCLE_FILE'])
        assert self.params['pin']==CENTER==digest(file)
        center=load(file)
        assert digest(file)==CENTER
        self.tables={t:{k:v.to(device) for k,v in r.items()} for t,r in center['tables'].items()}
        for k in ('risk','actor'):
            assert center[k]==self.params[k]==RECEIPT[k]
        assert center['table']==self.params['law']==RECEIPT['table']
        assert self.params['nets']==center['nets']
        assert tuple(model)==tuple(self.params['model'])
        assert all(torch.equal(self.params['model'][k].cpu(),v.cpu()) for k,v in model.items())
        event('RENEW_FIT',rule,FIT,CENTER)

    @torch.no_grad()
    def rank(self,alg,feature,obs,age,birth):
        assert not alg.critic.is_recurrent
        value=alg.critic(obs).flatten()
        y,p,pred=score(self.rule,self.params,self.tables,feature,value,age,birth)
        return y,p,pred,value
