"""Collect exactly the rows used by the unmodified gradient estimator. No additional actions."""
from pathlib import Path
import torch
from stream_credit import reference,paths
from stream_order import FIRST,FULL
from refit_credit import RefitScores

FIELDS=(150,2304,8,8,8,1,1,1,1)
WIDTH=sum(FIELDS)


def packet(st,adv,ages,lanes,mask):
    i,t=torch.where(mask)
    j=lanes[i]
    fields=(st.observations['policy'][t,j],st.observations['perception'][t,j],st.actions[t,j],
            *[p[t,j] for p in st.distribution_params],st.values[t,j],
            ages[i,t,None],t[:,None],adv[t,j,None])
    assert tuple(z.shape[1] for z in fields)==FIELDS
    rows=torch.cat(fields,1).detach()
    assert rows.dtype==torch.float32
    return rows


def pack_paths(t,st,adv,age,ref,when,before,lanes,running):
    assert t>=FIRST and t%32==0
    done=st.dones[...,0].bool()
    _,loc,b,mask,_=reference(t,age[:,ref],done[:,ref])
    lane=ref[loc]
    live=torch.where(running)[0]
    support,_,_=paths(t,when,before,lanes,running,done)
    keep=torch.cat((mask,support[live]))
    selected=torch.cat((lane,lanes[live]))
    keys=torch.cat((FULL*b+lane,live))
    # The copy lane's old clock before a fork refers to the displaced environment.
    # The duplicated observation and action in the prefix use the source's clock.
    start=torch.cat((b,when[live]-before[live]))
    tick=t+torch.arange(32,device=start.device)[None,:]
    true_age=tick-start[:,None]
    suffix=tick>=torch.cat((b,when[live]))[:,None]
    assert (age[:,selected].T[keep&suffix]==true_age[keep&suffix]).all()
    assert ((true_age[keep]>=0)&(true_age[keep]<350)).all()
    rows=packet(st,adv,true_age,selected,keep)
    assert torch.isfinite(rows).all() and (keep.sum(1)>0).all()
    assert keys.unique().numel()==len(keys)
    return keys.tolist(),rows.cpu().split(keep.sum(1).tolist())


def finish_paths(rows,keys,span,age,clock):
    assert len(keys)==len(set(keys))==len(span)==len(age)==len(clock)
    mat=[]
    for k,n,a,t in zip(keys,span,age,clock,strict=True):
        r=torch.cat(rows.pop(k))
        assert r.shape==(n,WIDTH) and 0<n<=350-a
        assert torch.equal(r[:,-3],torch.arange(a,a+n))
        assert torch.equal(r[:,-2],torch.arange(t,t+n)%32)
        mat.append(r)
    return dict(keys=torch.tensor(keys,dtype=torch.long),span=torch.tensor(span,dtype=torch.long),
                rows=torch.cat(mat) if mat else torch.empty((0,WIDTH),dtype=torch.float32))


def collect(rows,ref,clock,ages,length):
    assert len(clock)==len(ages)==len(length)
    prefix=torch.minimum(clock%32,ages)
    keys=(ref['birth']*FULL+ref['lane']).tolist()
    baseline=finish_paths(rows,keys,ref['steps'].tolist(),[0]*len(keys),ref['birth'].tolist())
    forks=finish_paths(rows,list(range(len(clock))),(length+prefix).tolist(),
                       (ages-prefix).tolist(),(clock-prefix).tolist())
    assert not rows
    paths=forks['rows'].split(forks['span'].tolist())
    for j,k in enumerate(prefix[::2].tolist()):
        x,y=paths[2*j:2*j+2]
        assert torch.equal(x[:k,:-1],y[:k,:-1])
        assert len(x)>k and len(y)>k
    forks.update(prefix=prefix,clock=clock,age=ages)
    return baseline,forks


class VarianceScores(RefitScores):
    def __init__(self,*args):
        super().__init__(*args)
        self.saved={}

    def segment(self,t,actor,st,adv,age,slot,ratio,probe=None):
        assert self.full_backward and not torch.is_grad_enabled()
        keys,items=pack_paths(t,st,adv,age,self.ref,self.when,self.age,self.lanes,self.running)
        for k,r in zip(keys,items,strict=True):
            self.saved.setdefault(k,[]).append(r)
        super().segment(t,actor,st,adv,age,slot,ratio,probe)

    def result(self):
        ref,steps,gain=super().result()
        self.tapes=collect(self.saved,ref,self.when.cpu(),self.age.cpu(),self.length.cpu())
        return ref,steps,gain

    def breakdown(self):
        return dict(**super().breakdown(),tapes=self.tapes)


def export(folder,index,rank,extra):
    from state_risk import digest
    from sense_actor import BUNDLE
    proof={}
    for name,tape in zip(('reference','pairs'),extra.pop('tapes'),strict=True):
        p=Path(folder)/f'rows-{name}-{index}-{rank}.pt'
        with p.open('xb') as f:
            torch.save(tape,f)
        proof[name]=dict(sha=digest(p),rows=len(tape['rows']),paths=len(tape['span']),bytes=p.stat().st_size)
    extra['tape_info']=proof
    return dict(rows=proof,sensor=BUNDLE)
