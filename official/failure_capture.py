"""Read-only terminal classification and per-episode actor-gradient diagnostics."""
import torch
from mirror_noise import MirrorNoise
from mirror_scores import MirrorScores
from stream_order import FIRST,END,FULL


def observed_scores(old,new,x,v,age,weight,*,observe=None):
    """Keep the sealed training head byte-identical. Replay only its frozen input transform."""
    from refit_head import scores
    from fork_head import representation
    predictions=scores(old,new,x,v,age,weight)
    if observe is not None:
        u=representation(old['model'],x,v,age)
        observe.update(risk81=u[:,256:259].float().cpu().contiguous(),value81=v.detach().cpu().clone())
    return predictions


def summarize(y,w,reason,scale,sums):
    """Full episodes from ordinary reference lanes only. No weighting in the first output."""
    n,p=y.shape
    assert reason.shape==w.shape==(n,) and scale.shape==(p,)
    assert y.dtype==torch.float32 and reason.dtype==torch.long
    assert sums.shape==(3,p) and sums.dtype==scale.dtype==torch.double
    classes=torch.arange(3,device=y.device)
    out=[]
    for x,r,k in zip(y.split(6),reason.split(6),w.split(6),strict=True):
        z=x.double()
        mask=(r[:,None]==classes).double()
        assert (mask.sum(1)==1).all()
        sums.add_((mask*k.double()[:,None]).T@z)
        out.append(torch.stack((z.square().sum(1),(z*scale).square().sum(1)),1))
    return torch.cat(out).cpu()


class Endpoints(MirrorNoise):
    def __init__(self,device):
        super().__init__(device)
        self.code=torch.full((END-FIRST,FULL),-1,device=device,dtype=torch.int8)
        self.cursor=FIRST

    def done(self,ended,success,unsafe):
        super().done(ended,success,unsafe)
        assert self.cursor<END
        # Keep both bits when success and unsafe coincide. Unsafe takes priority.
        bits=success.to(torch.int8)+2*unsafe.to(torch.int8)
        self.code[self.cursor-FIRST].copy_(torch.where(ended,bits,-1))
        self.cursor+=1

    def classes(self,keys,birth,span):
        assert birth.shape==span.shape==(len(keys),)
        loc=torch.as_tensor(keys,dtype=torch.long,device=birth.device)
        assert torch.equal(loc//FULL,birth)
        end=birth+span-1
        assert (birth>=FIRST).all() and (span>0).all() and (end<self.cursor).all()
        v=self.code[end-FIRST,loc%FULL]
        assert (v>=0).all() and (v<=3).all()
        return torch.where(v>=2,1,torch.where(v==1,0,2)).long()

    def archive(self):
        assert self.cursor==END
        ids=torch.where(self.code.flatten()>=0)[0]
        return dict(end=(ids+FIRST*FULL).int().cpu(),bits=self.code.flatten()[ids].cpu())


def observe():
    """One observer per block. The caller creates noise before the score bank."""
    hook=None

    def factory(device):
        nonlocal hook
        assert hook is None or hook.cursor==END
        hook=Endpoints(device)
        return hook

    class Observed(MirrorScores):
        def __init__(self,order,centers,scale):
            super().__init__(order,centers,scale)
            self.tape=hook
            assert self.tape is not None and self.tape.cursor==FIRST
            self.vectors=scale.new_zeros((3,len(scale)),dtype=torch.double)
            self.saved=[]

        def consume(self,keys,birth,span,w):
            y=super().consume(keys,birth,span,w)
            code=self.tape.classes(keys,birth,span)
            g=summarize(y,w,code,self.scale,self.vectors)
            self.saved.append((torch.tensor(keys,dtype=torch.long),code.cpu(),g))
            return y

        def breakdown(self):
            data=super().breakdown()
            assert 'failure' not in data
            if self.saved:
                ids,code,norm=(torch.cat(x,0) for x in zip(*self.saved,strict=True))
            else:
                ids,code=torch.empty(0,dtype=torch.long),torch.empty(0,dtype=torch.long)
                norm=torch.empty((0,2),dtype=torch.double)
            vectors=self.vectors.cpu()
            assert torch.isfinite(vectors).all() and torch.isfinite(norm).all()
            data['failure']=dict(ids=ids,code=code,norm=norm,vectors=vectors,**self.tape.archive())
            return data

    return Observed,factory
