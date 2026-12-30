"""All training slots, no checkpoint or five-bank inputs. First mechanical response only."""
import sys,os
from pathlib import Path
import numpy as np
from case_replay import EVAL,FIVE,COLS,AUX,INITIAL,PREVIOUS,Observer,digest

BASE=Path(__file__).resolve().parent
BANK='7b956cb0825e03b34334a2fb22e755da6a4b03bc908b2db01a630fb32d00f1b4'
READER='48a28ea787bdade7f88f66342d941f4817196c9bd6b529e3a7b0646e184ffbd8'
KEYS=('solver_fault','abnormal','assembly_contact_force','oob','success','time_out')
N=262144
INIT=8192
LANES=2560
BLOCK=LANES//5
STREAMS=(491391,491503)


def layout(cells,stream):
    assert stream in STREAMS
    assert cells.shape==(N,) and cells.dtype.kind in 'iu' and cells.min()==0 and cells.max()==34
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


def first(env,raw,variant,ix,mode):
    import five,torch
    obs=Observer(raw,ix,mode)
    try:
        act=torch.zeros(LANES,8,device=raw.device)
        act[:,7]=1. if mode=='open' else -1.
        env.step(act)
        y=torch.stack([raw.termination_manager.get_term(k) for k in KEYS],1).bool()
        assert obs.i==1 and y.shape==(LANES,6) and not y[:,-1].any()
        aux=obs.meta[0].cpu().clone()
        assert torch.equal(aux[:,7:],act.cpu())
        return dict(start=obs.initial.cpu(),limit=obs.limit.cpu(),post=obs.frames[0].cpu().clone(),
                    aux=aux,y=y.cpu())
    finally:
        five.rates=obs.original


def run(self,torch,TASKS,bank,output,seed):
    env=self.env
    raw=env.unwrapped
    assert raw.num_envs==LANES and int(env.max_episode_length)==375
    variant=raw.event_manager.get_term_cfg('assembly_variants').func
    acc=raw.event_manager.get_term_cfg('reset_strategies').func
    assert acc.state_data.shape==(INIT,72) and acc.state_cell_indices.shape==(INIT,)
    info=dict(tasks=list(acc.variant_names),tags=list(acc.state_tag_names),assets=acc.reset_assets)
    assert info['tasks']==list(TASKS)
    assert digest(bank)==BANK
    src=torch.load(bank,weights_only=True,map_location='cpu')
    assert src['info']==info and src['state'].shape==(N,72) and src['cells'].shape==(N,)
    assert torch.isfinite(src['state']).all()
    state=src['state'].to(env.device)
    cells=src['cells'].to(env.device)
    assert state.dtype==acc.state_data.dtype
    modes=('open','close')
    phase=os.environ['MECH_PHASE']
    assert phase in ('pilot','formal') and seed==STREAMS[0]
    desired=torch.tensor([variant.variant_names.index(t) for t in TASKS],device=env.device).repeat_interleave(BLOCK)
    reset=acc._sampler.reset
    ids=torch.arange(LANES,device=env.device)
    whole=[]
    def force(*args,**kw):
        return reset(*args,state_ids=ids,**kw)
    for order in STREAMS:
        picks,keep=layout(src['cells'].numpy(),order)
        batches=1 if phase=='pilot' else len(picks)
        for i,slots in enumerate(picks[:batches]):
            real=torch.tensor(slots,device=env.device)
            for m in modes:
                # Mirror the original gather. Overwrite only the rows about to be read.
                acc.state_data[:LANES].copy_(state[real])
                acc.state_cell_indices[:LANES].copy_(cells[real])
                acc._sampler.reset=force
                try:
                    env.reset()
                finally:
                    acc._sampler.reset=reset
                assert torch.equal(acc.sampled_slots,ids)
                assert torch.equal(acc.state_data[ids],state[real])
                assert torch.equal(acc.state_cell_indices[ids],cells[real])
                assert torch.equal(variant.variant_ids.long(),desired)
                assert torch.equal(variant.held_asset.mesh_variant_ids.torch.long(),desired)
                v=first(env,raw,variant,order+i,m)
                v.update(order=order,index=i,mode=m,slot=torch.from_numpy(slots),used=torch.from_numpy(keep[i]))
                print('MECH_BATCH',order,i,m,int(keep[i].sum()),v['y'][v['used']].sum(0).tolist(),flush=True)
                whole.append(v)
    d=dict(bank=BANK,collector=digest(Path(__file__)),eval=EVAL,reader=READER,phase=phase,
           flags=list(KEYS),initial=list(INITIAL),cols=list(COLS),aux=list(AUX),rows=whole)
    with output.open('xb') as f:
        torch.save(d,f)
    print('MECH_SAVED',phase,len(whole),digest(output),flush=True)


def program(text):
    start=text.index('@torch.inference_mode()\ndef evaluate(')
    end=text.index('gym.make = random_start',start)
    body="""@torch.inference_mode()
def evaluate(self,**kwargs):
    run(self,torch,TASKS,Path(mixed),output,seed)

"""
    code=text[:start]+body+text[end:]
    assert 'actor.load' not in code and 'OnPolicyRunner.learn = evaluate' in code
    return code


def main():
    bank=Path(os.environ['MIXED_BANK'])
    out=Path(os.environ['RESULT'])
    assert bank.name=='shared.pt' and bank.parent.name=='pool62' and digest(bank)==BANK
    assert out.parent.parent==bank.parents[2] and out.parent.name=='case119mechanics'
    assert out.name.startswith(os.environ['MECH_PHASE']) and out.suffix=='.pt' and not out.exists()
    assert os.environ['CUDA_VISIBLE_DEVICES'] in ('0','1')
    base=BASE/'evaluate.py'
    assert digest(base)==EVAL and digest(BASE/'five.py')==FIVE
    assert digest(BASE/'case_replay.py')==READER and digest(BASE/'pose_replay.py')==PREVIOUS
    code=program(base.read_text())
    exec(compile(code,str(base),'exec'),dict(__name__='__main__',__file__=str(base),run=run))


if __name__=='__main__':
    main()
