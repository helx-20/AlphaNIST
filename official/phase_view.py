"""Contact sampling hook in an isolated diagnostic process. The policy does not see these readings."""
from pathlib import Path
from hashlib import sha256
import sys
import warp as wp
import torch


@wp.kernel
def save_sample(values: wp.array2d(dtype=wp.vec3), result: wp.array2d(dtype=wp.vec3),
                counter: wp.array(dtype=int)):
    i=wp.tid()
    j=counter[0]
    if j>=0 and j<32:
        result[j,i]=values[i,0]


@wp.kernel
def advance(index: wp.array(dtype=int)):
    index[0]=index[0]+1


def copy_sample(values,result,index):
    assert values.shape==(result.shape[1],1) and result.shape[0]==32 and index.shape==(1,)
    wp.launch(save_sample,dim=values.shape[0],inputs=[values,result,index],device=values.device)
    wp.launch(advance,dim=1,inputs=[index],device=values.device)


def source_hash(obj):
    return sha256(Path(sys.modules[type(obj).__module__].__file__).read_bytes()).hexdigest()


class Meter:
    """Use the existing solver observables and the same filtered force matrix at each substep."""
    def __init__(self,raw):
        core=raw.sim.backend_manager.backend
        contact=raw.scene.sensors['assembly_contact'].contact_view
        stamp=source_hash(core)
        sensor=source_hash(contact)
        print('PHASE_CONFIG',stamp,sensor,core.num_substeps,core.decimation,core.handles_decimation(),
              core.solver_dt,contact.force_matrix.shape,flush=True)
        assert stamp=='3cc78190601e36b59939d7e43df1d5f458d95997f68f9f1496c9160f8aa844f6'
        assert sensor=='8d7c4b0efe8fdc28d6b96b50a4c6532564a9d04f9df200baf4a4e5ef6157c5d4'
        assert raw.num_envs==2560 and raw.cfg.decimation==4 and core.num_substeps==8
        assert abs(core.solver_dt-.00125)<1.e-8 and abs(raw.step_dt-.04)<1.e-7
        assert contact.force_matrix.shape==(2560,1)
        assert core.contact_observables is not None
        assert any(x is contact for x in core.contact_sensors.values())
        old=core.step_observables
        if old is not None:
            assert old.kinds.issubset(core.contact_observables.kinds)
        self.meta=dict(backend=stamp,sensor=sensor,decimation=int(raw.cfg.decimation),
                       internal=bool(core.handles_decimation()),dt=float(core.solver_dt),parts=core.num_substeps,
                       mode=str(core.deterministic_mode),every=core.cfg.collision_decimation)
        self.contact=contact
        self.buffer=wp.empty((32,2560),dtype=wp.vec3,device=core.device)
        self.idx=wp.zeros((1,),dtype=wp.int32,device=core.device)
        self.readings=wp.to_torch(self.buffer)
        self.num=wp.to_torch(self.idx)
        # Compile before the first graph capture, using only scratch state.
        copy_sample(contact.force_matrix,self.buffer,self.idx)
        torch.cuda.synchronize()
        self.num.zero_()
        self.core=core
        core.step_observables=core.contact_observables
        core.post_solver_substep_callbacks.append(self.record)
        core.invalidate_graph()
        self.samples=[]
        self.ns=[]

    def record(self,contacts,observables,state,dt):
        assert observables is self.core.contact_observables and contacts is self.core.contacts
        assert abs(dt-.00125)<1.e-8
        # No pose computation is needed for the force-only output. The backend's final
        # update still runs independently with the full state and original contacts.
        self.contact.update(None,contacts,observables=observables)
        copy_sample(self.contact.force_matrix,self.buffer,self.idx)

    def start(self):
        self.num.zero_()
        self.readings.fill_(float('nan'))

    def end(self):
        self.ns.append(self.num.clone())
        self.samples.append(torch.linalg.vector_norm(self.readings,dim=-1).transpose(0,1))

    def bind(self,env):
        step=env.step
        def call(cmd):
            self.start()
            v=step(cmd)
            self.end()
            return v
        env.step=call
        return step

    def finish(self,v):
        assert len(self.ns)==len(self.samples)==375
        counts=torch.cat(self.ns).cpu()
        print('PHASE_TICKS',counts[:3].tolist(),int(counts.min()),int(counts.max()),flush=True)
        assert counts.shape==(375,) and (counts==32).all()
        n=v['length'].cpu()
        used=torch.arange(375)[None,:]<n[:,None]
        z=torch.stack(self.samples,1)
        assert z.shape==(2560,375,32) and z.isfinite().all() and (z>=0).all()
        live=z[used.to(z.device)].contiguous().cpu()
        assert live.shape==(int(n.sum()),32)
        delta=torch.abs(live[:,-1]-v['path'][:,7])
        flags=(live[:,-1]>50)!=(v['path'][:,7]>50)
        print('PHASE_AGREE',len(live),float(delta.max()),int(flags.sum()),flush=True)
        assert not flags.any() and torch.allclose(live[:,-1],v['path'][:,7],atol=.002,rtol=2e-5)
        self.ns.clear()
        self.samples.clear()
        return live,counts
