"""Keep the complete reset, fork and terminal accounting for per-step splitting."""
from pathlib import Path
import torch
import torch.distributed as dist
from run_event import event
from score_split import State,FAN,SWEEP,counts

FIELDS=('tick','lane','root','slot','request','eligible','fan','copies','path_before','score')
DISCARD=('index','slot','parent_lane')
LEAVES=('index','root','slot','path','done','failed','safety')
CAPACITY=('resets','required','copies')
BUCKET=('steps','completed','failed','safety')


class ScoreAudit:
    def __init__(self,n,device,prefix,cutoff,method='score'):
        assert prefix and cutoff>0 and cutoff%32==0 and (cutoff+1)*n<2**31
        self.n=n
        self.prefix=prefix
        self.ticks=0
        self.cutoff=cutoff
        self.state=State(n,device,method)
        self.lanes=torch.arange(n,device=device)
        self.capacity=torch.zeros((cutoff,5,3),device=device,dtype=torch.long)
        self.requests=torch.zeros((2,5*FAN),device=device,dtype=torch.long)
        self.rows=[]
        self.discards=[]
        self.ends=[]
        self.bucket=torch.zeros((10,4),dtype=torch.long,device=device)
        self.total=torch.zeros_like(self.bucket)
        self.mass=torch.empty(cutoff,dtype=torch.float64,device=device)
        self.slots=None
        # Physical lane order, before assignment. The first action follows only
        # fresh resets and has no check. Include a zero sentinel row at tick 0.
        self.buffer=torch.zeros((min(3200,cutoff),n),device=device,dtype=torch.float32)
        self.frames=[]

    def apply(self,tick,acc,age,score,coin,splitter,obs,cover,pool,last):
        assert tick==self.ticks and 0<tick<self.cutoff
        task=(acc.sampled_cells%5).long()
        slots=acc.sampled_slots
        state=self.state
        w=acc.episode_ratio
        assert score.dtype==self.buffer.dtype
        self.buffer[tick%len(self.buffer)].copy_(score)
        p=state.plan(task,age,score,coin)
        a=p.src
        d=p.dst
        roots=cover.root
        self.capacity[tick]=torch.stack((p.resets,p.required,p.granted),1)
        for i,fan in enumerate((p.request,p.eligible)):
            self.requests[i].scatter_add_(0,task*FAN+fan-1,(age>0).long())
        torch._assert_async(((last==tick-age)&(last==roots//self.n)).all(),'lost parent clock')
        torch._assert_async((roots[p.fresh]==tick*self.n+p.fresh).all(),'invalid new identity')
        if not len(a):
            torch._assert_async((p.granted==0).all(),'missing fork')
            return 0
        assert len(d)>0
        pool.record(tick,p)
        # Keep integer identities exact, including those above 2**24.
        self.rows.append(torch.stack((torch.full_like(a,tick),a,roots[a],slots[a],
                                      p.request[a],p.eligible[a],p.fan,p.fan-1,
                                      state.path[a],score[a].double()),1))
        s=a[p.owner]
        self.discards.append(torch.stack((roots[d],slots[d],s),1).int())
        # The destination's previous episode has already terminated. Do not touch
        # its reward, done or value bootstrap, even on a 32-action boundary.
        splitter.copy(s,d,obs)
        cover.copy(s,d)
        state.transfer(task,w,last,p)
        torch._assert_async(((slots[d]==slots[s])&(age[d]==age[s])&
                             (cover.root[d]==cover.root[s])&(last[d]==last[s])).all(),
                            'incomplete fork')
        return len(d)

    def record(self,tick,root,slots,task,age,w,done,failed,safety,contact,resets):
        """Read the just-saved PPO root ledger before the next policy action."""
        assert tick==self.ticks+1 and tick<=self.cutoff
        self.ticks=tick
        state=self.state
        if tick==1:
            torch._assert_async(((age==0)&(root==self.lanes)&(w==1)).all(),'unexpected first assignment')
            self.capacity[0,:,0]=counts(task)
        torch._assert_async(((root//self.n+age==tick-1)&(w==state.base/state.path)).all(),
                            'incorrect reset age or path weight')
        torch._assert_async(((~safety|failed)&(~failed|done)).all(),'termination mismatch')
        self.mass[tick-1]=w.double().sum()
        final=tick==self.cutoff
        ids=self.lanes if final else torch.where(done)[0]
        self.ends.append(torch.stack(((tick-1)*self.n+ids,root[ids],slots[ids],
                                      state.path[ids],done[ids],failed[ids],safety[ids]),1).int())
        if final:
            self.tail=resets[done].long().clone()
        # Slots group 0 contains all descendants (including sources). Group 1
        # contains all unbranched transitions regardless of thinning correction.
        branch=state.path>1
        self.slots.add(slots,task,torch.where(branch,.5,1.),age,done,failed,safety,contact)
        v=torch.stack((torch.ones_like(done),done,failed,safety),1).long()
        j=task+5*(~branch).long()
        self.bucket.index_add_(0,j,v)
        self.total.index_add_(0,j,v)
        state.reset(done)

    def retain(self,tick):
        start=self.frames[-1][1] if self.frames else 0
        assert start<tick<=start+len(self.buffer) and start%3200==0
        self.frames.append((start,tick,self.buffer[:tick-start].to('cpu',copy=True)))

    @torch.inference_mode()
    def flush(self,tick,multi,primary):
        self.retain(tick)
        if multi:
            dist.all_reduce(self.bucket)
        if primary:
            event('SCORE_BUCKETS',tick,self.bucket.view(2,5,4).tolist())
        self.bucket.zero_()

    @torch.inference_mode()
    def save(self,tick,rank):
        assert tick==self.cutoff==self.ticks and self.rows
        if not self.frames or self.frames[-1][1]!=tick:
            self.retain(tick)
        p=Path(f'{self.prefix}-{rank}.pt')
        rows=torch.cat(self.rows).cpu()
        discarded=torch.cat(self.discards).cpu()
        ends=torch.cat(self.ends).cpu()
        capacity=self.capacity.cpu()
        assert rows.dtype==torch.float64 and len(discarded)==int(rows[:,7].sum())
        assert len(discarded)==int(capacity[:,:,2].sum()) and int(self.total[:,0].sum())==tick*self.n
        assert len(ends)==int(capacity[:,:,0].sum())
        with p.open('xb') as stream:
            torch.save(dict(ticks=tick,rank=rank,method=self.state.method,scale_sha=SWEEP,scales=self.state.cut.cpu(),
                            fields=list(FIELDS),rows=rows,discard_fields=list(DISCARD),discarded=discarded,
                            leaf_fields=list(LEAVES),ends=ends,capacity_fields=list(CAPACITY),
                            capacity=capacity,requests=self.requests.cpu().view(2,5,FAN),
                            bucket_fields=list(BUCKET),bucket=self.total.cpu().view(2,5,4),
                            mass=self.mass.cpu(),tail=self.tail.cpu(),scores=self.frames),stream)
        event('SCORE_END',rank,tick,len(rows),len(discarded),len(ends))
