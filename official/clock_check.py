"""Independent NumPy reconstruction from reset order and terminal failures."""
import numpy as np


class Check:
    def __init__(self,proof,seed,width,tasks,at,slots,adapt):
        self.n=width
        assert proof['adaptive'] is adapt
        self.adapt=adapt
        self.owner=np.full(len(tasks),width,dtype=int)
        self.level=np.full(len(tasks),4,dtype=int)
        self.chosen=np.zeros(width,dtype=int)
        self.voting=np.zeros(width,bool)
        self.moves=np.zeros((3,2,2),int)
        self.bylead=np.zeros((3,5),int)
        self.episodes=np.zeros((3,3),int)
        self.tasks=tasks
        self.slots=slots
        self.at=at
        self.height=np.zeros(len(tasks),dtype=np.int64)
        self.recent=np.full(len(tasks),-1,dtype=np.int64)
        self.offset=np.zeros(width,dtype=np.int64)
        self.active=np.full(width,-1,dtype=np.int64)
        self.rows=proof['rows'].numpy()
        assert self.rows.dtype==np.int32 and self.rows.shape==(len(at)-width,4)
        self.proof=proof
        self.cross=0
        self.bucket=np.zeros((3,5,5),dtype=np.int64) # fresh, after short, replay x task x steps,ends,ok,safety,timeout
        self.begun=np.zeros((4,5),dtype=np.int64)
        self.loaded=np.zeros((3,len(tasks)),dtype=np.int64)
        self.closed=np.zeros_like(self.loaded)
        self.toss=np.random.Generator(np.random.PCG64(seed+907000)).integers(
            0,2**32,size=len(at)-width,dtype=np.uint32)<2**31
        self.coupled=np.zeros(width,dtype=np.int64)
        self.used=0
        self.started=0
        self.shift=0
        self.back=0
        self.unmatured=0
        self.events=0

    def before(self,t,ix,lane,slot,age):
        if t==0:
            assert not self.offset.any() and len(lane)==self.n
            self.begun[0]=np.bincount(self.tasks[slot],minlength=5)
        if len(lane) and t>0:
            j=slice(ix.start-self.n,ix.stop-self.n)
            assert np.array_equal(self.active[lane],self.rows[j,0])
            assert np.array_equal(self.offset[lane],self.rows[j,1])
        assert (age+self.offset<350).all()
        self.bucket[:,:,0]+=np.bincount(5*self.coupled+self.tasks[slot],minlength=15).reshape(3,5)

    def close(self,t,edge,slot,age,bad,sf):
        width=self.n
        done=self.at[edge]%width
        assert (age[bad[~sf]]+self.offset[bad[~sf]]==349).all()
        label=np.zeros(width,dtype=np.int64)
        label[bad]=2-sf.astype(np.int64)
        x=5*self.coupled[done]+self.tasks[slot[done]]
        self.bucket[:,:,1]+=np.bincount(x,minlength=15).reshape(3,5)
        self.bucket[:,:,2:]+=np.bincount(3*x+label[done],minlength=45).reshape(3,5,3)
        # Determine the incoming reset from records strictly earlier than t.
        s=self.slots[edge]
        j=slice(edge.start-width,edge.stop-width)
        reused=done[self.offset[done]>0]
        np.add.at(self.episodes,(self.chosen[reused]//4,label[reused]),1)
        lead=np.where(self.toss[j]&(self.height[s]>0),self.level[s],0)
        new=np.where(lead>0,self.height[s]+8-lead,0)
        source=np.where(new>0,self.recent[s],-1)
        can=(lead>0)&(self.owner[s]==width)
        choose=np.where(can,done,width)
        np.minimum.at(self.owner,s,choose)
        vote=can&(self.owner[s]==done)
        expected=np.column_stack((source,new,lead,vote.astype(int)))
        assert np.array_equal(self.rows[j],expected)
        assert ((lead==0)|(new+lead<=350)).all()
        # Finish a previous designated retry, never the arriving one.
        outgoing=done[self.voting[done]]
        targets=slot[outgoing]
        ok=self.active[outgoing]==self.recent[targets]
        idx=self.chosen[outgoing]//4
        assert np.isin(self.chosen[outgoing],[2,4,8]).all()
        np.add.at(self.moves,(idx,(label[outgoing]>0).astype(int),ok.astype(int)),1)
        u=outgoing[ok]
        current=slot[u]
        assert np.array_equal(self.owner[current],u)
        assert np.array_equal(self.chosen[u],self.level[current])
        if self.adapt:
            self.level[current]=np.take([2,4,8],np.clip(idx[ok]+np.where(label[u]>0,1,-1),0,2))
        self.owner[current]=width
        self.voting[done]=vote
        self.chosen[done]=lead
        np.add.at(self.bylead,(lead[lead>0]//4,self.tasks[s[lead>0]]),1)
        short=(self.recent[s]>=0)&(self.height[s]==0)
        offered=self.height[s]>0
        status=np.where(short,1,np.where(new>0,2,0))
        if edge.start<len(self.at) and t+1==self.ticks:
            self.unmatured=int((new>0).sum())
        else:
            origin=np.where(offered,2+(new>0),short.astype(np.int64))
            self.begun+=np.bincount(origin*5+self.tasks[s],minlength=20).reshape(4,5)
            np.add.at(self.loaded,(status,s),1)
            self.used+=int((new>0).sum())
            self.started+=len(s)
        self.cross+=int(((self.offset[done]>0)&(new==0)).sum())
        # Only complete-start safety failures, smaller lane on a tie.
        ids=np.sort(bad[sf&(self.offset[bad]==0)])
        if len(ids):
            first=np.unique(slot[ids],return_index=True)[1]
            keep=ids[first]
            keys=slot[keep]
            self.height[keys]=np.maximum(0,age[keep]+1-8)
            self.recent[keys]=t*width+width-1-keep
            self.owner[keys]=width
            self.level[keys]=4
            np.add.at(self.closed[0],keys[self.height[keys]==0],1)
            np.add.at(self.closed[1],keys[self.height[keys]>0],1)
            self.events+=len(ids)
            self.back+=len(keys)
        self.active[done]=source
        self.offset[done]=new
        self.coupled[done]=status
        self.shift+=int(new.sum())

    def report(self):
        p=self.proof
        assert np.array_equal(self.moves,p['moves'].numpy())
        assert p['unique']==int((self.closed[1]>0).sum())
        assert self.bylead.sum()==p['count']
        assert np.array_equal(self.episodes.sum(0),self.bucket[2,:,2:].sum(0))
        assert np.array_equal(self.bylead.sum(1)-self.episodes.sum(1),
                              np.bincount(self.chosen[self.offset>0]//4,minlength=3))
        assert np.all(self.moves.sum(2)<=np.column_stack((self.episodes[:,0],self.episodes[:,1:].sum(1))))
        assert np.isin(self.level,[2,4,8]).all()
        assert int(self.moves.sum())==int(self.rows[:,3].sum())-int(self.voting.sum())
        if not self.adapt:
            assert not self.bylead[[0,2]].any()
        assert p['count']==self.used+self.unmatured and p['back_to_regular']==self.cross>0
        assert p['entered']==self.used and p['offset_sum']==self.shift and p['width']>2454
        err=p['max_error'].numpy()
        assert err.shape==(72,) and (err>=0).all() and err.max()<1.e-4
        assert self.bucket[:,:,0].sum()==self.n*self.ticks
        assert self.begun[3].sum()==self.used and self.begun.sum()==self.n+self.started
        assert np.array_equal(self.bucket[:,:,1],self.bucket[:,:,2:].sum(-1))
        assert (self.bucket[:,:,1].sum(1)<=np.array([self.begun[0].sum()+self.begun[2].sum(),
                                                    self.begun[1].sum(),self.begun[3].sum()])).all()
        def distinct(x):
            return np.bincount(self.tasks[x>0],minlength=5).tolist()
        return dict(adaptive=self.adapt,assigned=self.bylead.tolist(),decisions=self.moves.tolist(),
                    distinct=p['unique'],by_lead=self.episodes.tolist(),category=['regular','after_short','restart'],metrics=['steps','completed','success','safety','timeout'],
                    per_group=self.bucket.tolist(),start_groups=['fresh','after_short','eligible_fresh','restart'],
                    starts=self.begun.tolist(),return_to_regular=self.cross,offset_sum=self.shift,
                    last_unplayed=self.unmatured,events=self.events,slots_written=self.back,
                    short_distinct=distinct(self.closed[0]),short_seen=distinct(self.loaded[1]),
                    eligible_distinct=distinct(self.closed[1]),used_distinct=distinct(self.loaded[2]),
                    error=float(err.max()),played=self.used)
