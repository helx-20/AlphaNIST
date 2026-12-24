"""Change only weights used by the optimizer. Raw branch accounting remains available for reconstruction."""
import torch


def adjust(w,lineage):
    assert w.shape==lineage.shape and w.dtype==lineage.dtype==torch.float32
    torch._assert_async(((lineage==.25)|(lineage==.5)|(lineage==1.)|(lineage==4/3)).all(),'invalid lineage')
    # Recover p/q exactly for half/quarter branches by power-of-two scaling.
    return torch.where(lineage==.25,2.*w,torch.where(lineage==.5,(2.*w)*0.7071067811865476,w))


class Relax:
    def __init__(self,shape,device):
        self.next=torch.empty(shape,dtype=torch.float32,device=device)
        self.views=[]
        self.consumed=0

    def record(self,index,w,lineage):
        self.next[index].copy_(adjust(w,lineage))

    def begin(self):
        assert self.consumed==len(self.views)
        raw=self.next.double().flatten()
        torch._assert_async((torch.isfinite(raw)&(raw>0)).all(),'invalid relaxed coefficients')
        actual=(raw*(raw.numel()/raw.sum())).float()
        self.views.append(actual)
        return actual

    def end(self,order,epochs,batches):
        assert epochs==5 and batches==4 and order.numel()==self.next.numel()
        self.consumed+=1

    def save(self,folder,ticks,seed):
        assert self.next.shape==(32,4096) and seed in (152,153)
        assert len(self.views)==self.consumed==ticks//32 and ticks in (1280,32000)
        actual=torch.stack(self.views).view(-1,32,4096).cpu()
        with (folder/f'relaxed-{seed}.pt').open('xb') as f:
            torch.save(dict(seed=seed,ticks=ticks,policy='sqrt-split',values=actual),f)
        print('RELAX_SAVED',seed,ticks,len(self.views),flush=True)
