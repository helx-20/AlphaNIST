"""Count collision searches and solver calls in the captured graph, without inspecting contact values."""
import warp as wp


@wp.kernel
def tick(x:wp.array(dtype=int),item:int):
    x[item]=x[item]+1


def install(cls,n,period):
    if not isinstance(cls,type):
        assert isinstance(cls,str)
        cls=cls._resolve()
    assert isinstance(cls,type) and not getattr(cls,'_clock_hook',False)
    old=cls.create_collision_pipeline
    solve=cls.step
    def add(x,index):
        wp.launch(tick,dim=1,inputs=[x,index],device=x.device)
    def start(self,**kw):
        p=old(self,**kw)
        counts=wp.zeros(4,dtype=wp.int32,device=p.device)
        wp.load_module(module=tick.module,device=p.device)
        before=p.collide
        def sample(*a,**k):
            add(counts,0 if k.get('dt')==period else 2)
            return before(*a,**k)
        p.collide=sample
        self._clock_counts=counts
        return p
    def step(self,*a,**k):
        # Native Newton calls ops.step(state, out, control, contacts, dt, ...).
        dt=a[4] if len(a)>4 else k['dt']
        add(self._clock_counts,1 if dt==.01/n else 3)
        return solve(self,*a,**k)
    cls.create_collision_pipeline=start
    cls.step=step
    cls._clock_hook=True
