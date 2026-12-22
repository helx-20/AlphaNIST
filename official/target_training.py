"""Hold each rank's catalog fixed across test-distribution continuation arms."""
from pathlib import Path
import hashlib
from run_event import event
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
    def __init__(self,env,bank,root,folder,mode,*,catalog_seed=None):
        from clone_state import Clone
        self.env=env
        self.raw=env.unwrapped
        self.seed=int(self.raw.cfg.seed)
        self.mode=mode
        self.folder=Path(folder).resolve(strict=True)
        if (not self.folder.is_relative_to((root/'target20').resolve(strict=True))
            or mode not in ('control','tree','guided','split')):
            raise ValueError('Use a dedicated target20 training folder and registered mode')
        catalog=self.seed if catalog_seed is None else catalog_seed
        self.path=self.folder/f'catalog-{catalog}.pt'
        if catalog_seed is not None and not self.path.is_file():
            raise FileNotFoundError(self.path)
        self.dest=self.folder/f'{mode}-{self.seed}.pt'
        if self.dest.exists():
            raise FileExistsError(self.dest)
        clone=Clone(self.raw)
        self.acc=clone.acc
        self.bank=bank
        self.physical=clone
        if self.path.exists():
            saved=load(self.path)
            if saved['seed']!=catalog or saved['info']!=bank['info']:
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

    def start(self,scores,high,*,combined_scores=None,model_digest=None,band_info=None):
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
        self.combined=combined_scores is not None
        self.proposal=None
        if self.combined:
            from adaptive_reset import high_risk
            assert self.mode=='tree' and model_digest and torch.isfinite(combined_scores).all()
            current=combined_scores.cpu()
            cells=acc.state_cell_indices.cpu()
            _,mask=high_risk(cells,current)
            source=self.folder/f'proposal-{self.seed}.pt'
            if not source.exists():
                with source.open('xb') as f:
                    torch.save(dict(scores=current,high=mask,bank=digest(self.path),model=model_digest),f)
            ref=load(source)
            assert ref['bank']==digest(self.path) and ref['model']==model_digest
            torch.testing.assert_close(high_risk(cells,ref['scores'])[1],ref['high'])
            changes=int(((mask>0)!=(ref['high']>0)).sum())
            delta=float((ref['scores']-current).abs().max())
            high=ref['high'].to(env.device)
            self.proposal=dict(sha=digest(source),model=model_digest,mix=1/9,period=8,
                               score_delta=delta,support_changes=changes)
            print('JOINT_START',self.seed,self.proposal['sha'],changes,delta,flush=True)
        acc.risk_support=high>0
        proposal=high if (self.mode=='guided' or self.combined) else None
        import os
        from search_trial import ONLINE,BLENDS
        method=os.getenv('NIST_SEARCH')
        if method in BLENDS:
            from blend_starts import BlendStarts
            assert self.mode=='tree' and not self.combined and proposal is None
            self.draw=BlendStarts(acc.state_cell_indices,self.seed+760000,method)
        elif method in ONLINE:
            assert self.mode=='control' and not self.combined and proposal is None
            if method=='rms':
                from rms_starts import RmsStarts
                self.draw=RmsStarts(acc.state_cell_indices,self.seed+760000)
            else:
                from online_starts import OnlineStarts
                self.draw=OnlineStarts(acc.state_cell_indices,self.seed+760000,method=method,band_info=band_info)
        else:
            self.draw=TestStarts(acc.state_cell_indices,self.seed+760000,proposal,mix=1/9 if self.combined else .5)
        self.draw.attach(acc,record_weight=not self.combined and method not in BLENDS)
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
        event('TARGET_START',self.mode,self.seed,self.sha,self.signature,self.max_score_change,
              self.support_changes,'age_zero',flush=True)

    @torch.inference_mode()
    def save(self,ticks,*,folder=None):
        summary=self.draw.audit()
        data=self.slots.data()
        counts=data['counts'].sum((0,1))
        assert int(counts[0])==self.env.num_envs*ticks
        assert summary['total']==self.env.num_envs+int(counts[1])
        dest=self.dest if folder is None else folder/self.dest.name
        with dest.open('xb') as f:
            torch.save(dict(ticks=ticks,mode=self.mode,seed=self.seed,bank=self.sha,material=self.material,
                            first=self.first,initial=self.signature,draw_summary=summary,
                            max_score_change=self.max_score_change,support_changes=self.support_changes,
                            proposal=self.proposal,draws=self.draw.counts.cpu(),p=self.draw.p.cpu(),q=self.draw.q.cpu(),slots=data),f)
        event('TARGET_END',self.mode,self.seed,ticks,summary['total'],counts.tolist(),flush=True)
