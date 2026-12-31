"""Mean-action evaluator. The original rollout code still owns the random stream and cap."""
import hashlib
import os
from pathlib import Path


def use_mean(module,args,kwargs,output):
    assert kwargs.get('stochastic_output') is True
    assert output.shape==module.output_mean.shape and output.shape[1]==8
    return module.output_mean


def main():
    import warp as wp
    wp.config.enable_backward=False
    import gymnasium
    import torch
    from rsl_rl.runners import OnPolicyRunner
    from isaaclab_rl.entrypoints import run_train_cli
    model=Path(os.environ['MODEL'])
    name=Path(os.environ['RESULT']).stem
    assert name in ('mzw85','mzw86','mzw88','mzw90','mza92','mza100','mza108','mza116') and model.parent.name==name
    s=torch.load(model,map_location='cpu',weights_only=True)['diagnostic']
    assert s['key']==name and s['mean_only'] and s['multiplier']==0
    here=Path(__file__).resolve()
    assert hashlib.sha256(here.with_name('evaluate.py').read_bytes()).hexdigest()=='310fa6c92500076645eccd835138dd66ad4358b98ee0e55330ac05e3bc0e3502'
    assert hashlib.sha256(here.with_name('mean_only.py').read_bytes()).hexdigest()=='4cdd130d29e6ef9dca8ccf6058c8ef89419a02b60f84f99c233b751df58b9d65'
    count=[0,0]
    def check(module,args,kwargs,output):
        assert not module.training and output.shape==(2560,8)
        count[1]+=1
        return use_mean(module,args,kwargs,output)
    initialize=OnPolicyRunner.__init__
    def start(self,*a,**kw):
        initialize(self,*a,**kw)
        count[0]+=1
        self.alg.actor.register_forward_hook(check,with_kwargs=True)
    OnPolicyRunner.__init__=start
    try:
        import evaluate
    except SystemExit as end:
        if end.code in (0,None):
            assert count==[1,3000],count
            print('MEAN_ACTIONS',name,*count,hashlib.sha256(here.read_bytes()).hexdigest(),flush=True)
        raise


if __name__=='__main__':
    main()
