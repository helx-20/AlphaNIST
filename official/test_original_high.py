"""Exercise the four native packages in isolated import contexts without GPU or rollouts."""
from types import SimpleNamespace as NS
from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory
import sys,os,copy,json,subprocess
import torch
import original_high as o


def rejected(fun,*args):
    try:fun(*args)
    except AssertionError:return
    raise AssertionError('must reject')


def check(w,k,folder):
    d,a=o.build(w,k)
    compute=folder/'code'
    reader=folder/'reader'
    code=o.write(compute,d,'version.sha')
    o.write(reader,a,'files.sha')
    old,test,m,cards,_,_=o.GROUPS[k]
    R=len(cards)
    os.environ.update(CLEAN_METHOD=m,CLEAN_SCORE_SHA='-',CLEAN_VERSION=k)
    sys.path[:0]=[str(compute/'core'),str(reader)]
    import clean_law as law,clean_engine as engine,clean_review as audit,clean_snapshot
    import search_trial as trial,pool_schedule as schedule
    audit.check_version(compute,code)
    assert audit.CERT==law.CERT==o.FULL and not law.full_catalog().any()
    with patch.dict(os.environ,{'MASK_DIR':'forbidden'}):rejected(law.full_catalog)
    cfg=NS(sim=NS(physics=NS(deterministic=False,deterministic_mode='not_guaranteed',
           collision_cfg=NS(rigid_contact_max=90000000),
           solver_cfg=NS(use_mujoco_cpu=False,use_mujoco_contacts=False,disable_sensors=False,nconmax=256,njmax=1024))))
    before=copy.deepcopy(cfg)
    engine.setup(cfg)
    assert cfg==before
    cfg.sim.physics.solver_cfg.disable_sensors=True
    rejected(engine.setup,cfg)
    fake=NS(nworld=4096,njmax=1024,naconmax=1048576)
    raw=NS(sim=NS(backend_manager=NS(backend=NS(solver=NS(mjw_data=fake)))))
    with patch('clean_engine.backend',return_value=dict(solver=False,sort=False,skip=False)) as b:
        engine.valid(raw,True)
        b.assert_called_once_with(raw,'n')
        fake.njmax=512
        rejected(engine.valid,raw,True)
    cells=torch.arange(262144)%35
    prob,q,cdf=law.make(cells,torch.ones_like(cells,dtype=torch.float64))
    assert torch.equal(prob,q) and (prob>0).all() and cdf[-1]==1. and (cdf.diff()>0).all()
    assert all(abs(prob[cells%5==j].sum().item()-.2)<1.e-10 for j in range(5))
    t=trial.Trial('growplain',96,7000)
    assert t.seeds==tuple(range(96,96+R)) and t.entropy==.006 and k in t.stem
    assert all(schedule.coefficient(7000,i+1)==.006 for i in range(7000))
    rejected(trial.Trial,'growplain',96,2000)
    assert audit.release_ok(1000,7000,352) and audit.release_ok(7000,7000,349)
    assert not audit.release_ok(7000,7000,352)
    if m=='base':
        print(k,'full catalog and native setup verified')
        return
    import global_draw as gd
    from global_draw import layout
    assert layout.__module__==('prefix_order' if k=='gsn' else 'global_quota')
    N=gd.N
    torch.manual_seed(140001)
    order=torch.randperm(N)
    wgt=torch.ones(N,dtype=torch.float64)
    vec=torch.randn(N,3,dtype=torch.float64)
    X=vec.view(-1,4,3)
    drawer=NS(gen=torch.Generator().manual_seed(190),st=None,seed=96,failed=torch.arange(N)%9==0,
        alg=NS(actor=None,gpu_world_size=R,entropy_coef=.006,num_learning_epochs=5,num_mini_batches=4))
    with patch('global_draw.measure',return_value=X@X.mT),patch('global_draw.dist.is_initialized',return_value=True),patch('global_draw.dist.get_world_size',return_value=R):
        indices,norm=gd.organize(drawer,order,wgt,R)
    use=indices.bincount(minlength=N)
    assert 1<=use.min()<=use.max()<=20 and len(indices)==20*65536//R
    assert torch.equal(indices,layout(use,order,drawer.ledger[0][74].long(),2*R).flatten())
    if k=='gdn':
        assert (use==2).sum()==(use==3).sum()==N//2
    else:
        assert use.max()>=6
    ref=vec.mean(0)
    means=torch.zeros(20,3,dtype=torch.float64)
    for j in range(20):
        picks=layout(use,order,torch.tensor(j),2*R)
        assert picks.shape==(20,65536//R)
        rows=(vec[picks]*norm[picks].unsqueeze(-1)).mean(1)
        torch.testing.assert_close(rows.mean(0),ref,rtol=0.,atol=1.e-12)
        means+=rows/20
    torch.testing.assert_close(means,ref.expand_as(means),rtol=0.,atol=1.e-12)
    print(k,R,'20 offsets',float((means-ref).abs().max()))


if __name__=='__main__':
    if len(sys.argv)==2:
        for label in o.GROUPS:subprocess.run([sys.executable,__file__,sys.argv[1],label],check=True)
        print('OK',len(o.GROUPS))
    else:
        torch.set_num_threads(1)
        with TemporaryDirectory() as tmp:check(Path(sys.argv[1]),sys.argv[2],Path(tmp))
