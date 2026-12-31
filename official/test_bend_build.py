"""Run on CPU with both original sealed releases present in the working directory."""
from pathlib import Path
import copy,json,sys,tempfile,subprocess


def bad(fn):
    try:
        fn()
    except (ValueError, AssertionError, RuntimeError, IndexError, KeyError):
        return
    raise AssertionError('negative test accepted')


def clocks():
    import numpy as np
    import torch
    from clock_index import Index
    from clock_check import Check
    from bend_clock import block,packed,unpack
    from wpick_replay import physical
    n=16
    size=25
    seed=94
    total=128*6
    task=np.arange(size)%5
    state=Index(n,size,'cpu',seed,True)
    rng=np.random.default_rng(37993)
    slots=torch.arange(n)%size
    born=torch.zeros(n,dtype=torch.long)
    at=[np.arange(n)]
    labels=[slots.numpy().copy()]
    grids=[]
    failures=[]
    offsets=[]
    safety=[]
    used=cross=0
    for tick in range(total):
        grids.append(slots.numpy().copy())
        offsets.append(state.offset.numpy().copy())
        age=tick-born
        stop=age+state.offset==349
        end=torch.from_numpy(rng.random(n)<.07)
        end[0]=False
        end|=stop
        unsafe=end&torch.from_numpy(rng.random(n)<.55)&~stop
        bad_end=unsafe|stop
        failures.append(bad_end.numpy().copy())
        safety.append(unsafe.numpy().copy())
        ids=torch.where(end)[0].flip(0)
        # The simulation can reset lanes in a different order from terminal coverage.
        next_slots=torch.from_numpy(rng.integers(size,size=len(ids)))
        new,_=state.pick(next_slots,ids)
        state.close(slots,end,bad_end)
        state.put(tick,slots,age,unsafe)
        cross+=int(((state.offset[ids]>0)&(new==0)).sum())
        state.offset[ids]=new
        if tick+1<total:
            used+=int((new>0).sum())
        slots[ids]=next_slots
        born[ids]=tick+1
        at.append((tick+1)*n+ids.numpy())
        labels.append(next_slots.numpy())
    at,labels=map(np.concatenate,(at,labels))
    cut=np.searchsorted(at//n,np.arange(total+2))
    rows=torch.cat(state.log)
    proof=dict(rows=rows,unique=state.next_free,adaptive=True,moves=state.moves,count=int((rows[:,1]>0).sum()),
               back_to_regular=cross,entered=used,offset_sum=int(rows[:,1].long().sum()),width=2600,
               max_error=torch.zeros(72))
    c=Check(proof,seed,n,task,at,labels,True)
    c.ticks=total
    carried=(np.full(n,-1),np.full(n,-1))
    for t in range(0,total,128):
        sl=slice(cut[t],cut[t+128])
        a,b=physical(carried,at[sl],labels[sl],t,n)
        assert np.array_equal(b,np.array(grids[t:t+128]))
        carried=(a[-1].copy(),b[-1].copy())
        age=np.arange(t,t+128)[:,None]-a//n
        done=np.sort(at[cut[t+1]:cut[t+129]]-n*(t+1))
        take=rng.random((4,n)).repeat(32,axis=0)<.25
        def columns(x):
            return torch.from_numpy(np.array(x).reshape(4,32,n).transpose(0,2,1).reshape(4*n,32))
        lost=np.asarray(failures[t:t+128])
        hard=np.asarray(safety[t:t+128])
        terminal=np.zeros(n*128,bool)
        terminal[done]=True
        bank=dict(failed=columns(lost),audit_safe=columns(hard),dones=columns(terminal)[:,:,None])
        x=packed(bank)
        sel=np.flatnonzero((take&lost).ravel())
        mark=hard.ravel()[sel]
        ids,h=unpack(x,done,take,sel,mark)
        assert np.array_equal(ids,np.flatnonzero(lost.ravel())) and np.array_equal(h,hard.ravel()[ids])
        assert len(sel)>0
        bad(lambda:unpack(x,done,take,sel,~mark))
        bad(lambda:unpack(x.flip(0),done,take,sel,mark))
        bad(lambda:unpack(x,done[done!=ids[-1]],take,sel,mark))
        bad(lambda:unpack(x,done,take,sel[1:],mark[1:]))
        prior=block(c,t,cut,a,b,age,ids,h)
        assert np.array_equal(prior,np.array(offsets[t:t+128]))
    summary=c.report()
    assert summary['played']==used>0 and summary['return_to_regular']==cross>0
    assert np.asarray(summary['per_group'])[:,:,4].sum()>0
    assert c.bucket[2,:,0].sum()==np.count_nonzero(offsets)
    assert sum(c.bucket[:,:,1].ravel())==len(at)-n
    assert total*4096<2**31 and 512000*4096+4095<2**31
    return used


def check(tag,root):
    import torch,numpy as np
    torch.set_num_threads(1)
    from wpick_review import METHODS,Trial,schedule,SEEDS,ident,UPDATES
    from wpick_replay import verify_step,correct
    from wpick_transfer import location
    from wpick_rollout import manifest,correction,split_counts
    from pick_bracket import checked,evidence,ordinary
    from clock_state import CAPACITY,SIZE
    from target_training import fingerprint
    assert CAPACITY==SIZE==262144 and UPDATES==4000 and SEEDS==(94,95)
    assert [c.at for c in schedule(36)]==[2048,4608] and [c.at for c in schedule(4000)]==[256000,512000]
    assert Trial('growplain',94,4000).stem==ident(tag,113000)[0]==ident(tag,116000)[0]
    assert Trial('growplain',94,36).stem==ident(tag,112036)[0]
    assert str(location(Path('/tmp'),tag,116000)).endswith('bend116/116000/'+tag+'_five_4096_0')
    for age in (112000,112035,112037,116001,117000):
        bad(lambda:ident(tag,age))
    base=ordinary(root,94)
    assert not any(x['changed'] for x in evidence(base,94,root)['changes'])
    def preflight(tweak):
        events=[]
        def emit(*args):events.append(args)
        a=base['actions']
        cb=checked(emit,94,a,None)
        for i in range(32):
            triple=[a[0][k][i] for k in ('before','after','actions')]
            if tweak and i==tweak[0]:triple[tweak[1]]='0'*64
            cb('GROW_ACTION',94,i,*triple)
        cb('GROW_BEFORE_UPDATE',94,'not compared across different lengths')
        assert events[-1]==('PACKET_STREAM_OK',94,32)
    preflight(None)
    for i in range(32):
        for j in (0,1):
            bad(lambda:preflight((i,j)))
    bad(lambda:preflight((0,2)))
    random=torch.Generator().manual_seed(197)
    for rank in (0,1):
        for u in (1,36,2000,2001,4000):
            n=80
            w=torch.rand(4*n,32,generator=random)*1.9+.01
            a=torch.randn(4*n,32,1,generator=random)
            a[:n]*=.01
            a[-6:]*=25
            aux,pi,ids,frac=manifest(dict(weights=w,returns=a,values=torch.zeros_like(a)),u,rank)
            assert np.array_equal(pi,np.full(n*4,.25))==(tag=='bendr')
            picked=correction(w[ids].T,pi,ids)
            z=picked.double()
            row=dict(step=u,aux=aux,pi=torch.from_numpy(pi),ids=torch.from_numpy(ids.astype(np.int32)),offset=frac,
                     groups=split_counts(torch.arange(4*n*32).view(4*n,32)%5,a.squeeze(-1)>.75,ids),
                     weight=float(z.sum()),mass=float(w.double().mean()),maximum=float(z.max()),avg=0.,sd=1.,
                     original=float(w[ids].double().sum()),square=float(z.square().sum()),
                     fixed=fingerprint([picked.contiguous()]),proof='1'*64,used='2'*64)
            groups,_=verify_step(row,METHODS[tag],rank,u,n)
            assert (groups==0).sum()==n*32
            raw=w.reshape(4,n,32).transpose(1,2).reshape(128,n).numpy()
            correct(row,raw,n)
            bad(lambda:verify_step(dict(row,offset=1.),METHODS[tag],rank,u,n))
            bad(lambda:verify_step(dict(row,ids=row['ids'].roll(1)),METHODS[tag],rank,u,n))
            bad(lambda:verify_step(dict(row,pi=row['pi']+.01),METHODS[tag],rank,u,n))
            bad(lambda:correct(dict(row,fixed='0'*64),raw,n))
    print(tag,'clocked restarts',clocks(),'prefix, stream, draws, correction OK')


def build():
    from bend_build import HERE,RULES,derive,original,CHANGE
    t,_,_=original('road116stepwisev1')
    for tag in RULES:
        train,proof=derive(tag,112,'a'*40)
        assert {k for k in t if t[k]!=train[k]}==CHANGE
        assert not set(proof)&train.keys(),set(proof)&train.keys()
        assert train['commit_guard.py'].count(b'recovery.verify_dones')==2
        assert train['packet_rollout.py'].count(b'self.verify_dones(')==1
        with tempfile.TemporaryDirectory(prefix='bend-check-') as tmp:
            for path,files in [('train',train),('proof',proof)]:
                for k,b in files.items():
                    p=Path(tmp)/path/k
                    p.parent.mkdir(parents=True,exist_ok=True)
                    p.write_bytes(b)
            subprocess.run([sys.executable,'-I',str(Path(__file__).resolve()),tag,str(HERE)],cwd=tmp,check=True)
    bad(lambda:derive('bendx',112,'a'*40))
    bad(lambda:derive('bendw',110,'a'*40))


if __name__=='__main__':
    if len(sys.argv)==1:build()
    else:
        sys.path[:0]=[str(Path(d).resolve()) for d in ('proof','train')]
        check(*sys.argv[1:])
