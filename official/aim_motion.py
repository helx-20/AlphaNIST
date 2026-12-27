"""Action drift on the same historical inputs. Descriptive only, no outcomes or simulator calls."""
from pathlib import Path
import json,sys
import torch
from actor_audit import network,inference
from state_risk import digest,load
from sense_actor import head,coefficients,FORK,BUNDLE
from fork_head import load_frozen,representation
from focus_live import direction
from aim_panel import ARMS,REF,AGES,origin,label,LOCK
from focus_motion import INPUT,SNAP,inputs,value_network,measure
from reach_source import source
from steer_source import ORIGINAL
from steer_policy import BASE
from slot_probe import read

HERE=Path(__file__).resolve().parent


def aligned(x,y,s,u,task):
    """Project separately at each observation, keeping every row in the energy denominator."""
    assert x.shape==y.shape==u.shape==(len(task),8) and s.shape==(8,)
    assert torch.isfinite(x+y+u).all() and (s>0.).all() and torch.isfinite(s).all()
    d=(y-x)/s
    length=u.norm(dim=1)
    good=length>0
    unit=u/torch.where(good,length,1.)[:,None]
    along=(d*unit).sum(1)
    perp=(d-along[:,None]*unit).square().sum(1)
    total=d.square().sum(1)
    torch.testing.assert_close(total,along.square()+perp,rtol=2.e-12,atol=1.e-13)
    torch.testing.assert_close((d-u).square().sum(1),(along-length).square()+perp,rtol=2.e-12,atol=1.e-13)
    def calc(w):
        n=int(w.sum())
        assert n
        valid=good&w
        return dict(n=n,defined=int(valid.sum()),same=int((valid&(along>0)).sum()),
                    over=int((valid&(along>length)).sum()),
                    length=float(length[w].mean()),along=float(along[w].mean()),
                    orthogonal2=float(perp[w].mean()),parallel2=float(along[w].square().mean()),
                    axis_residual2=float((along[w]-length[w]).square().mean()),
                    motion2=float(total[w].mean()))
    return [calc(task>=0)]+[calc(task==i) for i in range(5)]


@torch.inference_mode()
def run(root,a):
    assert a in AGES and digest(HERE/'AIM_TRAIN_CN.md')==LOCK
    torch.set_num_threads(2)
    torch.manual_seed(891)
    obs,age,task=inputs(root)
    net=network(obs)
    path,rec=source(root,ORIGINAL)
    assert digest(path)==rec['sha']==BASE and rec['age']==72000
    ck=load(path)
    mu,sd=inference(net,obs,ck['actor_state_dict'])
    value=value_network(obs)
    value.load_state_dict(ck['critic_state_dict'],strict=True)
    critic=torch.cat([value(batch) for batch in obs.split(1024)]).flatten()
    risk=load_frozen(Path('anchor85pilot/forkhead76.pt'),FORK,'cpu')['model']
    model=head(Path('Sensitivity88v1Sealed.pt'),'cpu')
    cloud=obs['perception'].reshape(len(obs),768,3)[:,::16].flatten(1)
    p=representation(risk,torch.cat((obs['policy'],cloud),1),critic,age)[:,256:258]
    b=coefficients(model,obs['policy'],mu.float(),critic,p,age,task)
    u,cap=direction(b)
    from aim_match import collect
    rows={}
    outputs={}
    files={}
    earlier=read(f'redoMotion{a}.json',files)
    assert earlier['inputs']==INPUT and earlier['initial']==BASE and earlier['age']==a
    assert earlier['code']==digest(HERE/'focus_motion.py')
    for m in ARMS:
        name=label(m,a)
        f,v=origin(m,a).source(root,name)
        assert digest(f)==v['sha'] and v['age']==a*1000
        out=inference(net,obs,load(f)['actor_state_dict'])
        outputs[m]=out
        rows[m]=dict(label=name,sha=v['sha'],sd=out[1].tolist(),metrics=measure((mu,sd),out,u,task))
        if m in REF:
            assert rows[m]==earlier['rows'][m]
        axis=aligned(mu,out[0],sd,u,task)
        for r,s in zip(rows[m]['metrics'],axis,strict=True):
            assert abs(r['all8']['motion']**2-s['motion2'])<=1.e-10*max(1.,s['motion2'])
        rows[m]['axis']=axis
    assert len(set(v['sha'] for v in rows.values()))==len(ARMS)
    return dict(age=a,files=files,code=digest(Path(__file__)),samples=len(task),inputs=INPUT,initial=BASE,origin=SNAP,
                seal=LOCK,head=BUNDLE,risk=FORK,sd=sd.tolist(),limited=int(cap.sum()),rows=rows,
                response=collect((mu,sd),outputs,u,task,rows))


if __name__=='__main__':
    assert len(sys.argv)==3
    print(json.dumps(run(Path(sys.argv[1]),int(sys.argv[2])),indent=1,allow_nan=False))
