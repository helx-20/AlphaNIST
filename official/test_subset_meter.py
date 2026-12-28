"""Replay 128 toy ticks through the same grouping path, independent of Isaac."""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from test_balance_feature import Small,Obs
from subset_meter_entry import build
import subset_meter as study
from balance_feature import Feature,Pool


class Draw:
    def __init__(self,s,r,loss):
        self.loss=loss
        self.cursor=0
        self.weights=torch.empty(s.actions.shape[:2])
        self.tasks=torch.empty_like(self.weights,dtype=torch.long)
        self.failed=torch.empty_like(self.weights,dtype=torch.bool)


def fp(seq):
    from hashlib import sha256
    return sha256(seq[0].numpy().tobytes()).hexdigest()


def manual(seed):
    torch.default_generator.manual_seed(seed)


def sweep(alg,draw,pilot):
    assert pilot and draw.cursor==32 and torch.equal(alg.storage.dones.flatten(),draw.failed.flatten())
    # Full toy gradient with the selected group's own denominators.
    s=alg.storage
    d=SimpleNamespace(n=study.N,t=32,avg=float((s.returns-s.values).mean()),
                      sd=float((s.returns-s.values).std()+1e-8),mass=float(draw.weights.double().mean()))
    g,_,_=Feature(alg.actor).fixed(alg,draw,d,False)
    return torch.stack((g,g*2)),dict(mass=float(draw.weights.double().sum()),failure=int(draw.failed.sum()))


@torch.no_grad()
def mock():
    torch.manual_seed(12)
    t,n=32,64
    s=SimpleNamespace(step=t,clear=lambda:setattr(s,'step',0))
    actor=Small()
    alg=SimpleNamespace(actor=actor,storage=s,entropy_coef=.006)
    pool=Pool()
    for j in range(4):
        s.observations=Obs(a=torch.randn(t,n,37))
        s.actions=torch.stack([actor(s.observations[i]) for i in range(t)])
        s.actions_log_prob=torch.empty(t,n,1)
        for i in range(t):
            actor(s.observations[i])
            s.actions_log_prob[i,:,0]=actor.get_output_log_prob(s.actions[i])
        s.distribution_params=(s.actions*.8+1,s.actions*0+1)
        for key in ('values','advantages','rewards','returns'):
            setattr(s,key,torch.randn(t,n,1))
        d=Draw(s,0,True)
        d.weights.uniform_(.03,1.2)
        d.failed=torch.rand(t,n)<.15
        d.tasks=torch.randint(0,5,(t,n))
        s.dones=d.failed.unsqueeze(-1)
        d.cursor=t
        pool.keep(s,d)
    rec=dict(failed=int(pool.bank['failed'].sum()),seed=237,index=980990,rank=0)
    dim=sum(p.numel() for p in actor.parameters())
    deps=dict(target_training=SimpleNamespace(fingerprint=fp),risk_draw=SimpleNamespace(RiskDraw=Draw))
    with patch.dict(sys.modules,deps),patch.multiple(study,N=n,DIM=dim,sweep=sweep), \
         patch.object(study.dist,'all_reduce',lambda v:v.mul_(2)), \
         patch.multiple(torch.cuda,manual_seed=manual,get_rng_state=torch.get_rng_state):
        g=study.evaluate(alg,pool,rec,True)
        def replay(alg,weights,index,rank,pilot):
            assert pilot and alg.storage.step==32 and 72992<=index<72996
            values=[torch.linspace(.01,.02,dim)+j for j in range(2)]
            return values,dict(records=[dict(order=str(index)+str(j)) for j in (0,1,0)])
        alg.learning_rate=.001
        alg.optimizer=SimpleNamespace(param_groups=[dict(lr=.001)])
        with patch.multiple(study,steps=lambda a:1680020,replay=replay):
            y=study.updates(alg,pool,rec,True)
            assert y.dtype==torch.float64 and y.shape==(3,dim)
            for method in study.METHODS:
                for a,b in zip(rec['replay']['groups'][method],rec['groups'][method]['entries'],strict=True):
                    assert (a['mass'],a['failure'],a['ids'])==(b['mass'],b['failure'],b['order'])
    assert g.shape==(3,2,dim)
    for v in rec['groups'].values():
        assert max(x['relative_sweep'] for x in v['entries'])<1e-5
        assert abs(v['within'][1]/v['within'][0]-4)<1e-6
    counts=rec['selection']['multiplicity']
    assert counts==[y['count'] for y in rec['coverage']]
    assert sum(j*v for j,v in enumerate(counts))==4*n
    assert sum(sum(y['failed']) for y in rec['coverage'])==rec['failed']
    assert sum(j*sum(y['failed']) for j,y in enumerate(rec['coverage']))==rec['failed']
    print('three methods, matched replay, row energy, observed first batch, full means and coverage passed')


if __name__=='__main__':
    torch.set_num_threads(2)
    mock()
    assert len(study.schedule('formal'))==96 and not set(study.schedule('pilot')).intersection(study.schedule('formal'))
    assert study.WARM>=350 and study.STEPS-study.WARM==128
    code=build(Path('reachgrowplain84v1/train.py'))
    assert 'original' in code.co_names
