"""Read-only joint and solver inputs before the motion substeps of one diagnostic action."""
from pathlib import Path
from hashlib import sha256
import torch
import warp as wp


@wp.kernel
def write_first(x: wp.array2d(dtype=float), index: wp.array(dtype=int), dst: wp.array2d(dtype=float)):
    u,v=wp.tid()
    if index[0]==0:
        dst[u,v]=x[u,v]


@wp.kernel
def next_action(index: wp.array(dtype=int)):
    index[0]=index[0]+1


class Capture:
    def __init__(self,raw):
        backend=raw.sim.backend_manager.backend
        import inspect
        self.stamp=sha256(Path(inspect.getfile(type(backend))).read_bytes()).hexdigest()
        assert self.stamp=='3cc78190601e36b59939d7e43df1d5f458d95997f68f9f1496c9160f8aa844f6'
        n=raw.num_envs
        assert n==2560 and raw.cfg.decimation==4
        self.ptr=wp.zeros((1,),dtype=wp.int32,device=backend.device)
        self.counter=wp.to_torch(self.ptr)
        self.device=backend.device
        self.data={}
        self.views={}
        self.src={}
        for name,tensor in [('position',raw.scene['robot'].data.joint_pos_target.torch)]+[
                (key,wp.to_torch(getattr(backend.control,key))) for key in ('joint_target_q','joint_target_qd','joint_f')]:
            print('INPUT_VIEW',name,list(tensor.shape),tensor.dtype,flush=True)
            assert tensor.dtype==torch.float32 and tensor.numel()>0
            assert tensor.numel()%n==0
            self.views[name]=tensor.view(n,-1)
            self.src[name]=wp.from_torch(self.views[name])
            self.data[name]=wp.zeros(self.views[name].shape,dtype=wp.float32,device=backend.device)
        assert tuple(self.views['position'].shape)==(n,9)
        self.record()
        torch.cuda.synchronize()
        self.counter.zero_()
        backend.post_actuator_callbacks.append(self.record)
        backend.invalidate_graph()

    def record(self):
        for key,m in self.src.items():
            wp.launch(write_first,dim=m.shape,inputs=[m,self.ptr,self.data[key]],device=self.device)
        wp.launch(next_action,dim=1,inputs=[self.ptr],device=self.device)

    def step(self,fn,*args):
        self.counter.zero_()
        for m in self.data.values():
            wp.to_torch(m).fill_(float('nan'))
        value=fn(*args)
        n=int(self.counter.item())
        first={k:wp.to_torch(m).cpu().clone() for k,m in self.data.items()}
        assert n==4 and all(t.isfinite().all() for t in first.values()),n
        return value,dict(n=n,inputs=first)
