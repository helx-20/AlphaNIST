"""No simulation. Test the exact replay and ensure an unrelated input cannot pass."""
from pathlib import Path
import torch,sys
from aim_device import replay
from aim_live import networks,fixed,feedback,BASE,BUNDLE
from focus_motion import inputs
from sense_actor import FORK,head
from reach_source import source
from steer_source import ORIGINAL
from fork_head import load_frozen


@torch.inference_mode()
def trial(root,device):
    torch.set_num_threads(2)
    obs,age,task=inputs(root)
    path,_=source(root,ORIGINAL)
    model=head(Path('Sensitivity88v1Sealed.pt'),device)
    ranker=load_frozen(Path('anchor85pilot/forkhead76.pt'),FORK,device)['model']
    obs,task,age=obs[:4096].to(device),task[:4096].to(device),age[:4096].to(device)
    nets=networks(path,device)
    x,s,value,risk,b=fixed(nets,ranker,model,obs,age,task)
    mu,sd=x+.05,torch.ones_like(x)
    a=obs['policy']
    for tag in ('aimstep','rayzero'):
        v,_,u,diag=feedback(tag,mu,sd,x,s,b)
        info=dict(policy=a,perception=obs['perception'],age=age,task=task,b=b,x=x,sd=sd,mu=mu,
                  v=v,u=u,diag=diag,hazard=risk,value=value)
        r={k:z[:128].cpu() for k,z in info.items()}
        r['tick']=0
        adv=dict(tag=tag,base=BASE,bundle=BUNDLE,sd=s.cpu(),examples=[dict(index=0,items=[r])])
        assert replay(adv,device,path,ranker,model)==128
        print('PASS padded teacher replay',device,tag)
        r['perception']=r['perception'].flip(0)
        try:
            replay(adv,device,path,ranker,model)
        except AssertionError:
            continue
        raise AssertionError('wrong inputs')


if __name__=='__main__':
    dev=sys.argv[2] if len(sys.argv)>2 else 'cpu'
    assert dev in ('cuda:0','cpu')
    if dev!='cpu':
        torch.backends.cuda.matmul.allow_tf32=True
    trial(Path(sys.argv[1]),dev)
