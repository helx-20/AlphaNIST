"""Policy-independent first-step screening. Covers all slots of all banks, including never-drawn eval slots."""
from pathlib import Path
import os
import numpy as np
from stable_engine import digest, backend, configure

BANK='7b956cb0825e03b34334a2fb22e755da6a4b03bc908b2db01a630fb32d00f1b4'
READER='48a28ea787bdade7f88f66342d941f4817196c9bd6b529e3a7b0646e184ffbd8'
KEYS=('solver_fault','abnormal','assembly_contact_force','oob','success','time_out')
N=262144
INIT=8192
LANES=2560
BLOCK=LANES//5
STREAMS=(491391,491503)


def layout(cells,stream):
    N=len(cells)
    assert cells.shape==(N,) and cells.dtype.kind in 'iu' and cells.min()==0 and cells.max()<=34
    rng=np.random.default_rng(stream)
    ids=[rng.permutation(np.flatnonzero(cells%5==t)) for t in range(5)]
    size=max(map(len,ids))
    blocks=(size+BLOCK-1)//BLOCK
    grid=np.arange(blocks*BLOCK).reshape(blocks,BLOCK)
    takes=np.concatenate([a[grid%len(a)] for a in ids],1)
    use=np.concatenate([grid<len(a) for a in ids],1)
    assert takes.shape==use.shape==(blocks,LANES) and np.array_equal(np.sort(takes[use]),np.arange(N))
    assert np.all(cells[takes]%5==np.arange(LANES)//BLOCK)
    return takes,use



SEEDS=(0,8741,2454000,2454100,2454200,2454300)
BANKS=(BANK,'3dab54f39b8247f86ef75a69f02b16b72c0799987c1f479ed7df41c41ce88f69','cc148ee4533470a6114c46e09040e29b968a7300d2f22dfd765f7ae2b0c5ee5f','1727fade06416cbb068da51629c87abd0cedefb3c05275aa7e72841d76b825b9','6d6d4082dda5962d7cf180b815f92cca9cf32956276da1fad909e5c819ab61cb','8159e9c56b21436577b0b80b2002eb571915ad2270216055837cf26a30f6762d')
SAFE=(0.,-.5,0.,-1.45,0.,1.2,0.)
EVAL='310fa6c92500076645eccd835138dd66ad4358b98ee0e55330ac05e3bc0e3502'
FIVE='1a75d0a133a3388bd10d1d93137a938cc626eee2bc5ed8db22b3ae1942e76f4e'


def data(root,group):
    import torch
    bank=root/'fiveBanks'/str(SEEDS[group])/'bank.pt' if group else root/'target20/pool62/shared.pt'
    assert digest(bank)==BANKS[group]
    b=torch.load(bank,weights_only=True,map_location='cpu')
    n=INIT if group else N
    assert b['state'].shape==(n,72) and b['cells'].shape==(n,)
    assert b['state'].isfinite().all() and not b['state'][:,22:31].count_nonzero()
    return b


def run(self,torch,TASKS,bank,output,seed):
    env=self.env
    raw=env.unwrapped
    assert raw.num_envs==LANES and int(env.max_episode_length)==375 and seed==STREAMS[0]
    engine=backend(raw)
    variant=raw.event_manager.get_term_cfg('assembly_variants').func
    acc=raw.event_manager.get_term_cfg('reset_strategies').func
    assert acc.state_data.shape==(INIT,72) and acc.state_cell_indices.shape==(INIT,)
    info=dict(tasks=list(acc.variant_names),tags=list(acc.state_tag_names),assets=acc.reset_assets)
    assert info['tasks']==list(TASKS)
    desired=torch.tensor([variant.variant_names.index(t) for t in TASKS],device=env.device).repeat_interleave(BLOCK)
    reset=acc._sampler.reset
    ids=torch.arange(LANES,device=env.device)
    def force(*args,**kw):
        return reset(*args,state_ids=ids,**kw)
    part=int(os.environ['SCREEN_PART'])
    assert part in (0,1)
    order=STREAMS[part]
    safe=torch.tensor(SAFE,device=env.device)
    whole=[]
    for k in (1,2,3,4,5,0):
        b=data(bank.parents[2],k)
        assert b['info']==info
        state=b['state'].to(env.device)
        cells=b['cells'].to(env.device)
        assert state.dtype==acc.state_data.dtype
        plans,masks=layout(b['cells'].numpy(),order)
        out=torch.zeros((len(state),2,3,6),dtype=torch.bool)
        for i,(slots,use) in enumerate(zip(plans,masks)):
            index=torch.tensor(slots,device=env.device)
            orig=state[index]
            moved=orig.clone()
            moved[:,13:20]=safe
            assert torch.equal(orig[:,:13],moved[:,:13]) and torch.equal(orig[:,20:],moved[:,20:])
            for m in range(2):
                act=torch.zeros(LANES,8,device=env.device)
                act[:,7]=1.-2*m
                for a in range(3):
                    expected=moved if a==1 else orig
                    acc.state_data[:LANES].copy_(expected)
                    acc.state_cell_indices[:LANES].copy_(cells[index])
                    acc._sampler.reset=force
                    try:
                        env.reset()
                    finally:
                        acc._sampler.reset=reset
                    assert torch.equal(acc.sampled_slots,ids) and torch.equal(acc.state_data[ids],expected)
                    assert torch.equal(acc.state_cell_indices[ids],cells[index])
                    assert torch.equal(variant.variant_ids.long(),desired)
                    assert torch.equal(variant.held_asset.mesh_variant_ids.torch.long(),desired)
                    assert torch.equal(raw.scene['robot'].data.joint_pos.torch,expected[:,13:22])
                    torch.manual_seed(order+i+50000)
                    env.step(act)
                    y=torch.stack([raw.termination_manager.get_term(j) for j in KEYS],1).bool()
                    assert not y[:,-1].any() and not y[:,0].any()
                    out[slots[use],m,a]=y.cpu()[use]
            if i%10==0 or i==len(plans)-1:
                print('SCREEN_PART',part,k,i,len(plans),int(use.sum()),flush=True)
        print('SCREEN_BANK',part,k,out.sum(0).tolist(),flush=True)
        whole.append((k,out))
    assert backend(raw)==engine
    x=dict(engine=engine,banks=BANKS,part=part,collector=digest(Path(__file__)),flags=KEYS,rows=dict(whole),order=order)
    with output.open('xb') as f:
        torch.save(x,f)
    print('SCREEN_SAVED',part,digest(output),flush=True)


def program(text):
    start=text.index('@torch.inference_mode()\ndef evaluate(')
    end=text.index('gym.make = random_start',start)
    body="""@torch.inference_mode()
def evaluate(self,**kwargs):
    run(self,torch,TASKS,Path(mixed),output,seed)

"""
    code=text[:start]+body+text[end:]
    assert 'actor.load' not in code and 'OnPolicyRunner.learn = evaluate' in code
    return code.replace('cfg.scene.num_envs = n','cfg.scene.num_envs = n\n        configure_screen(cfg)')



def main():
    base=Path(os.environ['CORE_DIR'])/'evaluate.py'
    out=Path(os.environ['RESULT'])
    assert digest(base)==EVAL and digest(base.with_name('five.py'))==FIVE
    assert out.parent.name=='screen130' and not out.exists()
    code=program(base.read_text())
    exec(compile(code,str(base),'exec'),dict(__name__='__main__',__file__=str(base),run=run,configure_screen=configure))


if __name__=='__main__':
    main()
