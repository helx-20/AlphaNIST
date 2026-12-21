"""Link failure terminals seen in PPO to actual slots and original reset identities."""
import torch

FIELDS=('index','root','slot','safety','weight','normalized_weight','draw_multiplicity')


class Coverage:
    def __init__(self,storage,path,loss):
        self.path=path
        if path.exists():
            raise FileExistsError(path)
        self.loss=loss
        n=storage.num_envs
        self.lanes=torch.arange(n,device=storage.device)
        self.root=self.lanes.clone()
        self.roots=self.lanes.new_empty((storage.num_transitions_per_env,n))
        self.slots=torch.empty_like(self.roots)
        self.safe=torch.empty_like(self.roots,dtype=torch.bool)
        self.failed=[]
        self.steps=[]
        self.ticks=0

    def copy(self,src,dst):
        self.root[dst]=self.root[src]

    def record(self,tick,slots,done,safety):
        assert tick==self.ticks+1
        i=self.ticks%len(self.roots)
        self.roots[i].copy_(self.root)
        self.slots[i].copy_(slots)
        self.safe[i].copy_(safety)
        self.root=torch.where(done,tick*len(self.lanes)+self.lanes,self.root)
        self.ticks=tick

    def consume(self,failed,weights,draw,normalized):
        n=failed.numel()
        assert self.ticks==(len(self.steps)+1)*len(self.roots)
        m=torch.zeros(n,device=draw.device,dtype=torch.long)
        m.scatter_add_(0,draw,torch.ones_like(draw))
        select=torch.where(failed.flatten())[0]
        rows=[len(self.steps)*n+select,self.roots.flatten()[select],self.slots.flatten()[select],
              self.safe.flatten()[select],weights.flatten()[select],normalized[select],m[select]]
        self.failed.append(torch.stack([x.double() for x in rows],1))
        self.steps.append(torch.stack(((m>0).sum(),m.sum(),(m>1).sum())))

    @torch.inference_mode()
    def save(self,ticks,*,folder=None):
        assert ticks==self.ticks==len(self.steps)*len(self.roots)
        table=torch.cat(self.failed).cpu()
        counts=torch.stack(self.steps).cpu()
        n=self.roots.numel()
        assert (counts[:,1]==n).all() and (counts[:,0]<=n).all()
        path=self.path if folder is None else folder/self.path.name
        with path.open('xb') as f:
            torch.save(dict(fields=list(FIELDS),rows=table,step_draws=counts,ticks=ticks,n=len(self.lanes),
                            loss=self.loss),f)
        print('PPO_COVERAGE',self.path.name,ticks,len(table),int((table[:,-1]>0).sum()),flush=True)
