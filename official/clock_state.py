"""Restore verified earlier inputs with a data-dependent lead of 2, 4 or 8."""
import torch
from clock_index import Index,BACK
from pool_catalog import WIDTH,SIZE

CAPACITY=131072


def controls(raw,physical,obs):
    a=raw.action_manager
    cmd=raw.scene['robot'].actuators.target_command
    out={'clock':raw.episode_length_buf,'action':a.action,'prev':a.prev_action,
         'mu':physical.mu,'friction':physical.friction,'warm':physical.warm}
    for k in ('arm_action','gripper_action'):
        x=a.get_term(k)
        out[k+'_raw']=x.raw_actions
        out[k+'_processed']=x.processed_actions
    for k in ('position','velocity','effort'):
        out[k]=getattr(cmd,k).torch
    for g,h in raw.observation_manager._group_obs_term_history_buffer.items():
        for k,b in h.items():
            name='history_'+g+'_'+k
            out[name+'_n']=b._num_pushes
            out[name]=b._buffer.transpose(0,1) if b._stack_dim_internal is None else b._buffer
    for k in sorted(obs.keys()):
        out['input_'+k]=obs[k]
    return out


class Layout:
    def __init__(self,x,n):
        self.slices={}
        self.width=0
        self.n=n
        for k,t in x.items():
            assert t.ndim>0 and t.shape[0]==n and t.dtype in (torch.float,torch.long,torch.int32),(k,t.shape,t.dtype)
            w=t.numel()//n
            self.slices[k]=slice(self.width,self.width+w)
            self.width+=w

    def pack(self,x,ids=None):
        n=self.n if ids is None else len(ids)
        parts=[]
        assert x.keys()==self.slices.keys()
        for k,s in self.slices.items():
            q=x[k] if ids is None else x[k][ids]
            parts.append(q.reshape(n,s.stop-s.start).float())
        return torch.cat(parts,1)

    def restore(self,x,ids,v):
        for k,s in self.slices.items():
            q=x[k]
            q[ids]=v[:,s].reshape(len(ids),*q.shape[1:]).to(q.dtype)


class Recovery:
    def __init__(self,target,adapt):
        from isaaclab_tasks.contrib.nist.utils import reset_state
        self.api=reset_state
        self.old=reset_state.set_reset_state
        self.raw=raw=target.raw
        self.acc=target.acc
        self.p=target.physical
        assert target.mode=='control' and raw.num_envs==WIDTH and raw.max_episode_length==350
        self.all=torch.arange(WIDTH,device=raw.device)
        self.bank=Index(WIDTH,SIZE,raw.device,target.seed,adapt)
        self.mu=self.p.mu.clone()
        self.friction=self.p.friction.clone()
        self.error=torch.zeros(72,device=raw.device)
        self.calls=self.reset_count=self.count=self.entered=0
        self.next_read=None
        self.pending=None
        self.phase=-1
        self.ends=torch.empty((32,WIDTH),device=raw.device,dtype=torch.bool)
        self.cross=torch.zeros((),dtype=torch.long,device=raw.device)
        self.off=torch.zeros((),dtype=torch.long,device=raw.device)
        reset_state.set_reset_state=self.reset

    def age(self):
        return self.raw.episode_length_buf-self.bank.offset

    def state(self,ids):
        return self.api.get_reset_state(self.raw,ids,self.acc.reset_assets,True)

    def remember(self,t,obs):
        # obs is exactly the input about to be passed to the original policy.
        assert t==self.calls and self.pending is None
        x=controls(self.raw,self.p,obs)
        if t==0:
            assert 'input_policy' in x and 'input_perception' in x
            self.layout=Layout(x,WIDTH)
            self.width=self.layout.width+73
            self.ring=torch.empty(BACK,WIDTH,self.width,device=self.raw.device)
            self.cache=torch.empty((CAPACITY,3,self.width),device=self.raw.device)
            self.levels=(2,4,8)
            print('RETURN_LAYOUT',self.width,[(k,tuple(v.shape)) for k,v in x.items()],flush=True)
        frame=self.ring[t%BACK]
        frame[:,:72]=self.state(self.all)
        frame[:,72]=self.acc.sampled_slots
        frame[:,73:]=self.layout.pack(x)
        if self.next_read is not None:
            ids,val=self.next_read
            torch._assert_async((frame[ids,72:]==val[:,72:]).all(),'old state changed before first action')
            self.entered+=len(ids)
            self.next_read=None
        self.phase=(t+1)%BACK

    def reset(self,env,states,env_ids,reset_assets,is_relative=False):
        assert env is self.raw and is_relative and reset_assets==self.acc.reset_assets
        assert self.pending is None and self.phase>=0
        all_ids=env_ids.long()
        slot=self.acc.sampled_slots[all_ids].long()
        off,lead=self.bank.pick(slot,all_ids)
        k=torch.where(off>0)[0]
        dst=all_ids[k]
        ptr=self.bank.pointer[slot[k]]
        torch._assert_async(((ptr>=0)&(ptr<len(self.cache))).all(),'unwritten clock')
        val=self.cache[ptr,lead[k]//4]
        torch._assert_async(((val[:,72]==slot[k])&(val[:,73]==off[k])&(off[k]+lead[k]<=350)&(off[k]>0)).all(),
                            'mismatched archived clock or slot')
        # The native setter still selects variants, writes root and joint states,
        # and is followed by the environment's usual sim.forward().
        states=states.clone()
        states[k]=val[:,:72]
        self.pending=(all_ids,off,dst,val)
        result=self.old(env,states,env_ids,reset_assets,is_relative=True)
        # Friction and mu are constant per destination except on a replay.
        self.p.mu[all_ids]=self.mu[all_ids]
        self.p.friction[all_ids]=self.friction[all_ids]
        for name in ('mu','friction'):
            z=getattr(self.p,name)
            z[dst]=val[:,73:][:,self.layout.slices[name]].reshape(len(dst),*z.shape[1:])
        return result

    def complete(self,t,slot,age,done,unsafe,obs,bad):
        assert t==self.calls+1 and self.phase==t%BACK
        self.calls=t
        self.ends[(t-1)%32]=done
        torch._assert_async((~unsafe|done).all(),'unsafe without done')
        # Read the old cache at reset before installing failures from this very step.
        torch._assert_async(((~unsafe|bad)&(~bad|done)).all(),'invalid failure flag')
        self.bank.close(slot,done,bad)
        keep=self.bank.put(t-1,slot,age,unsafe)
        if self.bank.next_free>len(self.cache):
            raise RuntimeError('recovery storage full, no replacement permitted')
        where=self.bank.pointer[slot[keep]]
        for j,lead in enumerate(self.levels):
            src=self.ring[(t-lead)%BACK,keep]
            torch._assert_async(((src[:,72]==slot[keep])&(src[:,73]==age[keep]+1-lead)).all(),
                                'source crossed terminal boundary')
            self.cache[where,j]=src
        if self.pending is None:
            torch._assert_async((~done).all(),'reset missing')
            return
        ids,off,dst,val=self.pending
        self.pending=None
        torch._assert_async((done[ids].all()&(done.long().sum()==len(ids))&
                             (self.raw.episode_length_buf[ids]==0).all()),'wrong reset or clock')
        self.reset_count+=len(ids)
        self.count+=len(dst)
        ordinary=ids[off==0]
        self.cross.add_((self.bank.offset[ordinary]>0).sum())
        self.off.add_(off.sum())
        x=controls(self.raw,self.p,obs)
        # Verify first normal action inputs following a replay before any writes.
        normal=((x['mu'][ordinary]==self.mu[ordinary]).all()&
                (x['friction'][ordinary]==self.friction[ordinary]).all()&
                (x['action'][ordinary]==0).all()&(x['prev'][ordinary]==0).all())
        for k,z in x.items():
            if k.startswith('history_') and k.endswith('_n'):
                normal=normal&(z[ordinary]==1).all()
        torch._assert_async(normal,'material or history leaked into ordinary reset')
        if len(dst):
            self.layout.restore(x,dst,val[:,73:])
            self.next_read=(dst,val)
            got=self.layout.pack(controls(self.raw,self.p,obs),dst)
            torch._assert_async(((got==val[:,73:]).all()&torch.isfinite(got).all()),
                                'recovery input, controller or history mismatch')
            errors=(self.state(dst)-val[:,:72]).abs().amax(0)
            torch.maximum(self.error,errors,out=self.error)
            torch._assert_async((self.error<1.e-4).all(),'physical state readback mismatch')
        self.bank.offset[ids]=off
        self.phase=-1

    def verify_dones(self,storage):
        recorded=storage.dones
        assert recorded.shape[:2]==self.ends.shape and recorded.numel()==self.ends.numel()
        torch._assert_async((recorded.reshape_as(self.ends)==self.ends).all(),
                            'GAE boundaries differ from environment termination flags')

    def leftover(self):
        return 0 if self.next_read is None else len(self.next_read[0])

    def end(self,ticks):
        assert self.pending is None and self.calls==ticks
        self.api.set_reset_state=self.old
        log=torch.cat(self.bank.log).cpu()
        assert log.shape==(self.reset_count,4)
        assert self.count==int((log[:,1]>0).sum()) and self.count>0 and int(self.cross)>0
        assert int(log[:,1].long().sum())==int(self.off)
        print('RETURN_DONE',self.count,int(self.cross),int(self.off),float(self.error.max()),flush=True)
        assert self.entered+self.leftover()==self.count
        return dict(entered=self.entered,rows=log,max_error=self.error.cpu(),count=self.count,back_to_regular=int(self.cross),
                    adaptive=self.bank.adapt,unique=self.bank.next_free,moves=self.bank.moves.cpu(),
                    offset_sum=int(self.off),width=self.width)
