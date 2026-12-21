"""Hold each rank's catalog fixed across test-distribution continuation arms."""
from pathlib import Path
import hashlib
import torch
from target_reset import TestStarts
from tree_slots import SlotAudit
from state_risk import load,digest


def fingerprint(tensors):
    h=hashlib.sha256()
    for value in tensors:
        h.update(value.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


class TargetTraining:
    def __init__(self,env,bank,root,folder,mode):
        from clone_state import Clone
        self.env=env
        self.raw=env.unwrapped
        self.seed=int(self.raw.cfg.seed)
        self.mode=mode
        self.folder=Path(folder).resolve(strict=True)
        if (not self.folder.is_relative_to((root/'target20').resolve(strict=True))
            or mode not in ('control','tree','guided','split')):
            raise ValueError('Use a dedicated target20 training folder and registered mode')
        self.path=self.folder/f'catalog-{self.seed}.pt'
        self.dest=self.folder/f'{mode}-{self.seed}.pt'
        if self.dest.exists():
            raise FileExistsError(self.dest)
        clone=Clone(self.raw)
        self.acc=clone.acc
        self.bank=bank
        self.physical=clone
        if self.path.exists():
            saved=load(self.path)
            if saved['seed']!=self.seed or saved['info']!=bank['info']:
                raise RuntimeError('Incompatible training catalog')
            for name in ('state','cells'):
                assert saved[name].shape==bank[name].shape and saved[name].dtype==bank[name].dtype
                bank[name].copy_(saved[name])
            for key in ('mu','friction'):
                field=getattr(clone,key)
                assert field.shape==saved[key].shape and field.dtype==saved[key].dtype
                field.copy_(saved[key])
        elif mode!='control' and self.seed<900:
            raise FileNotFoundError('Create the common rank catalog using the ordinary arm first')
        assert self.acc.state_data.data_ptr()==bank['state'].data_ptr()
        assert self.acc.state_cell_indices.data_ptr()==bank['cells'].data_ptr()

    def start(self,scores,high):
        clone=self.physical
        acc=self.acc
        env=self.env
        material=fingerprint([clone.mu,clone.friction])
        if not self.path.exists():
            with self.path.open('xb') as f:
                torch.save(dict(seed=self.seed,info=self.bank['info'],state=self.bank['state'].cpu(),
                                cells=self.bank['cells'].cpu(),mu=clone.mu.cpu(),friction=clone.friction.cpu(),
                                scores=scores.cpu(),high=high.cpu(),material=material),f)
        saved=load(self.path)
        assert saved['material']==material
        assert torch.equal(saved['state'],self.bank['state'].cpu())
        assert torch.equal(saved['cells'],self.bank['cells'].cpu())
        self.max_score_change=float((scores.cpu()-saved['scores']).abs().max())
        self.support_changes=int(((high.cpu()>0)!=(saved['high']>0)).sum())
        # Use exactly the reference proposal even if a repeated GPU probe differs.
        high=saved['high'].to(env.device)
        acc.risk_support=high>0
        self.draw=TestStarts(acc.state_cell_indices,self.seed+760000,high if self.mode=='guided' else None)
        self.draw.attach(acc)
        acc.sampled_slots.fill_(-1)
        obs,_=env.reset()
        assert not self.raw.episode_length_buf.any()
        assert not acc.success_monitor.success_size.any()
        assert self.draw.total==env.num_envs
        if self.mode=='guided':
            assert torch.equal(acc.episode_ratio,self.draw.ratio[acc.sampled_slots.long()])
        if self.mode in ('split','tree'):
            assert (acc.episode_ratio==1).all()
        assert fingerprint([clone.mu,clone.friction])==material
        self.slots=SlotAudit(acc.state_cell_indices,acc.state_tag_names)
        self.signature=fingerprint([acc.sampled_slots]+[obs[k] for k in sorted(obs.keys())])
        self.sha=digest(self.path)
        self.material=material
        self.first=acc.sampled_slots.cpu().clone()
        acc.target_training=self
        print('TARGET_START',self.mode,self.seed,self.sha,self.signature,self.max_score_change,
              self.support_changes,'age_zero',flush=True)

    @torch.inference_mode()
    def save(self,ticks):
        summary=self.draw.audit()
        data=self.slots.data()
        counts=data['counts'].sum((0,1))
        assert int(counts[0])==self.env.num_envs*ticks
        assert summary['total']==self.env.num_envs+int(counts[1])
        with self.dest.open('xb') as f:
            torch.save(dict(ticks=ticks,mode=self.mode,seed=self.seed,bank=self.sha,material=self.material,
                            first=self.first,initial=self.signature,draw_summary=summary,
                            max_score_change=self.max_score_change,support_changes=self.support_changes,
                            draws=self.draw.counts.cpu(),p=self.draw.p.cpu(),q=self.draw.q.cpu(),slots=data),f)
        print('TARGET_END',self.mode,self.seed,ticks,summary['total'],counts.tolist(),flush=True)
