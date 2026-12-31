"""Exercise the selected and omitted histories, the four methods and their independent audits."""
from pathlib import Path
import sys,tempfile,subprocess

if len(sys.argv)>1:
    sys.path.extend([sys.argv[2]])
from test_bend_build import bad,clocks


def effects():
    import numpy as np
    from pick_select import proportional,optimal
    from mid_audit import check,reference_w
    rng=np.random.default_rng(97114)
    for i in range(30):
        n=(8,400,4096)[i%3]
        score=np.exp(rng.normal(size=4*n)*1.8)
        s=rng.normal(size=4*n)-.37*score
        lo=np.maximum(.125,rng.uniform(0.,.24999,size=4*n))
        w=proportional(score,lo)
        np.testing.assert_allclose(reference_w(score,lo),w,rtol=0,atol=2.e-13)
        m,_=optimal(score**2,s[:,None],lo)
        h=(m+w)/2
        check(h,s,score,lo,True)
        check(m,s,score,lo,False)
        bad(lambda:check(w,s,score,lo,True))
        bad(lambda:check(m,s,score,lo,True))
        bad(lambda:check(h,s,score,lo,False))
        bad(lambda:check(.75*w+.25*m,s,score,lo,True))
    print('30 mixtures and 120 invalid controls')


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
    assert CAPACITY==SIZE==262144 and UPDATES==2000 and SEEDS==(94,95)
    assert [c.at for c in schedule(36)]==[2048,4608] and [c.at for c in schedule(2000)]==[256000]
    assert Trial('growplain',94,2000).stem==ident(tag,113000)[0]==ident(tag,114000)[0]
    assert Trial('growplain',94,36).stem==ident(tag,112036)[0]
    assert str(location(Path('/tmp'),tag,114000)).endswith('mid114/114000/'+tag+'_five_4096_0')
    for age in (112000,112035,112037,114001,115000,116000):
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
        for u in (1,36,1000,2000):
            n=80
            w=torch.rand(4*n,32,generator=random)*1.9+.01
            a=torch.randn(4*n,32,1,generator=random)
            a[:n]*=.01
            a[-6:]*=25
            aux,pi,ids,frac=manifest(dict(weights=w,returns=a,values=torch.zeros_like(a)),u,rank)
            assert np.array_equal(pi,np.full(n*4,.25))==(tag=='midr')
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
    from mid_build import HERE,RULES,derive
    effects()
    for tag in RULES:
        train,proof=derive(tag,112,'a'*40)
        assert b'len(self.cohorts)' in train['flow_hook.py']
        assert b'filename=f\'StepwiseGrowplainS{first}U4000.json' in proof['pick_bracket.py']
        assert not set(proof)&train.keys(),set(proof)&train.keys()
        assert train['commit_guard.py'].count(b'recovery.verify_dones')==2
        assert train['packet_rollout.py'].count(b'self.verify_dones(')==1
        with tempfile.TemporaryDirectory(prefix='mid-check-') as tmp:
            for path,files in [('train',train),('proof',proof)]:
                for k,b in files.items():
                    p=Path(tmp)/path/k
                    p.parent.mkdir(parents=True,exist_ok=True)
                    p.write_bytes(b)
            subprocess.run([sys.executable,'-I',str(Path(__file__).resolve()),tag,str(HERE)],cwd=tmp,check=True)
    bad(lambda:derive('midx',112,'a'*40))
    bad(lambda:derive('midw',110,'a'*40))


if __name__=='__main__':
    if len(sys.argv)==1:build()
    else:
        sys.path[:0]=[str(Path(d).resolve()) for d in ('proof','train')]
        check(*sys.argv[1:])
