"""Use the exact same model, nominations and reference births for all control contrasts."""
from pathlib import Path
from hashlib import sha256
import json
import os
from functools import partial
import torch
from stream_credit import reference,paths
from stream_order import FULL
from refit_credit import RefitScores
from control_fit import model,WIDTH
from control_batch import pack,FitTape
from control_cross import HeldTape,eligible

PILOT=25910
FORMAL=(('First',25100),('Second',25196),('Third',25292))


def configure(start,net,device,decision,receipt):
    audit=start==PILOT
    training=start==FORMAL[0][1] or audit
    if audit:
        # Nonconstant synthetic coefficients only test the analysis path.
        beta=torch.linspace(-.001,.001,WIDTH,dtype=torch.double,device=device)
        pin='synthetic'
    elif training:
        pin='train'
        beta=None
    else:
        assert start in [row[1] for row in FORMAL[1:]]
        data=Path(os.environ['CONTROL_FILE']).read_bytes()
        pin=sha256(data).hexdigest()
        assert pin==os.environ['CONTROL_PIN']
        z=json.loads(data)
        assert (z['mode'],z['count'],z['decision'],z['actual'])==('fit',96,decision,receipt['new'])
        beta=model(z['fit'],device)
    return partial(ControlScores,net=net,beta=beta,training=training,audit=audit,pin=pin)


class ControlScores(RefitScores):
    def __init__(self,order,centers,scale,*,net,beta,training,audit,pin):
        super().__init__(order,centers,scale)
        self.fit=FitTape(net,centers,audit) if training else None
        self.eval=HeldTape(net,beta,centers,scale,audit) if beta is not None else None
        assert (self.fit is not None and self.eval is not None)==audit
        self.pin=pin
        self.actor=None

    def segment(self,t,actor,st,adv,age,slot,ratio,probe=None):
        assert self.full_backward and self.actor is None and not torch.is_grad_enabled()
        done=st.dones[...,0].bool()
        _,loc,b,mask,_=reference(t,age[:,self.ref],done[:,self.ref])
        lane=self.ref[loc]
        keys=[FULL*int(c)+int(j) for c,j in zip(b.tolist(),lane.tolist(),strict=True)]
        if self.fit is not None and len(keys):
            self.fit.add(keys,pack(st,adv,age,lane),mask)
        if self.eval is not None:
            live=torch.where(self.running)[0]
            prefix,_,_=paths(t,self.when,self.age,self.lanes,self.running,done)
            keep=eligible(prefix[live],t,self.when[live])
            chosen=torch.cat((lane,self.lanes[live]))
            if len(chosen):
                packet=pack(st,adv,age,chosen)
                self.eval.add(actor,st,chosen,keys+live.tolist(),packet,torch.cat((mask,keep)),probe)
                del packet
        self.actor=actor
        super().segment(t,actor,st,adv,age,slot,ratio,probe)
        self.actor=None

    def consume(self,keys,birth,span,w):
        y=super().consume(keys,birth,span,w)
        if self.fit is not None:
            self.fit.closed(self.actor,keys,y,span,w)
        if self.eval is not None:
            self.eval.close(keys,y,span,w,False)
        return y

    def audit_part(self,j,delta,dt,w):
        super().audit_part(j,delta,dt,w)
        if self.eval is not None:
            rows=self.length.view(-1,2)[j:j+len(w)]
            assert torch.equal(rows[:,0]-rows[:,1],dt)
            self.eval.close(range(j,j+len(w)),delta,rows,w,True)

    def breakdown(self):
        x=super().breakdown()
        x['control_pin']=self.pin
        if self.fit is not None:
            x['equations']=self.fit.finish()
        if self.eval is not None:
            x['comparison']=self.eval.finish()
        return x
