"""One initial simulator, several five-bank jobs. Exact old trials outside the frozen exclusion set."""
from pathlib import Path
import os,sys,json,time
from initial_screen import EVAL,FIVE,digest,BANKS,SEEDS,INIT
from initial_mask import draw as clean_draw,read
from stable_engine import backend,configure


def replace(raw,old,new):
    assert raw.count(old)==1,old
    return raw.replace(old,new)


def program(raw):
    raw=replace(raw,'        cfg.scene.num_envs = n','        cfg.scene.num_envs = n\n        setup(cfg)')
    raw=replace(raw,'def evaluate(self, **kwargs):','def one(self):')
    raw=replace(raw,'slots = draw(acc.state_cell_indices.cpu(),trial_seed,nt,n//nt).to(env.device)',
                '''ordinary = draw(acc.state_cell_indices.cpu(),trial_seed,nt,n//nt)
                before,after = clean_draw(acc.state_cell_indices.cpu(),trial_seed,blocked,n//nt)
                assert torch.equal(before,ordinary)
                assert int((before!=after).sum())==review['replaced'][k]
                slots = after.to(env.device)''')
    raw=replace(raw,"    actor.eval()",'''    actor.eval()
    std=actor.distribution.std_param
    original_std=std.clone()
    assert std.shape==(8,) and (std>0).all()
    std.mul_(noise)
    assert torch.equal(std,original_std*noise)
    lo,hi=actor.distribution.std_range
    assert (std>=lo).all() and (std<=hi).all()''')
    raw=replace(raw,"    with output.open('x') as f:",'''    assert len(result['trials'])==8 and all(r['excluded']==0 and len(r['lane'])==n for r in result['trials'])
    assert result['bank']==review['bank']
    assert hashlib.sha256(torch.tensor([r['slots'] for r in result['trials']],dtype=torch.long).numpy().tobytes()).hexdigest()==review['paired']
    result['screen']=screen
    result['replaced']=review['replaced']
    result['engine']=engine
    result['noise']=noise
    result['original_std']=original_std.tolist()
    result['applied_std']=std.tolist()
    result['card']=[torch.cuda.get_device_name(),os.environ['CUDA_VISIBLE_DEVICES']]
    result['collector']=digest_file(adapter)
    result['host']=os.environ['EVAL_HOST']
    with temporary.open('x') as f:''')
    raw=replace(raw,'OnPolicyRunner.learn = evaluate',"""@torch.inference_mode()
def evaluate(self,**kwargs):
    global seed,mixed,model,output,blocked,review,screen,noise,engine,temporary
    assert five and not gear and n==2560 and five_seconds==15 and factor==.9
    assert not capture_dir and os.environ['FIVE_QUICK']=='1'
    assert not any(os.getenv(k) for k in ('RESET_TRIAL','REPEAT_SOURCE','NIST_ACTION_TAIL','NIST_VALUE_AUDIT'))
    engine=verify(self.env.unwrapped)
    screen=os.environ['CERT_SHA']
    root=Path(os.environ['BANK_ROOT'])
    jobs=json.loads(Path(os.environ['JOBS']).read_bytes())
    assert jobs and not any(Path(x['out']).exists() for x in jobs)
    for j in jobs:
        t0=clock()
        seed=j['seed']
        k=bank_seeds.index(seed)
        assert k in range(1,6)
        model=Path(j['model'])
        output=Path(j['out'])
        noise=j['noise']
        assert noise in (.6,.5,.4) and digest_file(model)==j['sha']
        mixed=str(root/'fiveBanks'/str(seed)/'bank.pt')
        assert digest_file(mixed)==bank_hash[k]
        blocked,review=read_mask(Path(os.environ['MASK_DIR']),k,screen)
        review['bank']=bank_hash[k]
        temporary=output.with_suffix('.partial')
        assert not output.exists() and not temporary.exists()
        print('CLEAN_START',model.stem,seed,noise,t0,flush=True)
        one(self)
        assert verify(self.env.unwrapped)==engine and digest_file(model)==j['sha']
        os.link(temporary,output)
        temporary.unlink()
        print('CLEAN_DONE',output.stem,seed,digest_file(output),clock()-t0,flush=True)

OnPolicyRunner.learn = evaluate""")
    return raw


def main():
    base=Path(os.environ['CORE_DIR'])/'evaluate.py'
    assert digest(base)==EVAL and digest(base.with_name('five.py'))==FIVE
    exec(compile(program(base.read_text()),str(base),'exec'),
         dict(__name__='__main__',__file__=str(base),adapter=Path(__file__),digest_file=digest,setup=configure,
              verify=backend,bank_seeds=SEEDS,bank_hash=BANKS,clean_draw=clean_draw,read_mask=read,clock=time.monotonic))


if __name__=='__main__':main()
