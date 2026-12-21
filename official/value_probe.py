"""Optional CPU diagnostic on the first episode of each held-out lane."""
import torch
from tensordict import TensorDict


AGES=(0,32,64,128,256,320)


class ValueProbe:
    """Keep sparse copies in RAM. Score only after the trial has finished."""
    def __init__(self):
        self.frames={}

    def record(self,age,obs,length):
        if age not in AGES:
            return
        assert age not in self.frames
        ids=torch.where(length.cpu()==0)[0]
        frame=TensorDict({k:obs[k].detach().cpu().index_select(0,ids)
                          for k in ('policy','perception')},batch_size=[len(ids)])
        self.frames[age]=(ids,frame)

    @torch.inference_mode()
    def finish(self,path,lanes,length):
        from isaaclab_tasks.contrib.nist.config.agents.models import SimBaModel
        assert tuple(self.frames)==AGES
        enc=dict(perception=dict(class_name='isaaclab_tasks.contrib.nist.config.agents.models:MLPEncoder',
                                 output_dim=128,hidden_dims=[256],activation='elu',last_activation='elu'))
        # The CPU model initialization may draw random numbers. Restore the stream.
        with torch.random.fork_rng(devices=[]),torch.device('cpu'):
            net=SimBaModel(self.frames[0][1][:2],dict(critic=['policy','perception']),'critic',1,
                           activation='swish',obs_normalization=True,encoder_cfg=enc).eval()
            data=torch.load(path,map_location='cpu',weights_only=False)
            clock=data['critic_state_dict']['mlp.0.weight'].shape!=net.mlp[0].weight.shape
            if clock:
                from warm_policy import attach_clock,with_age
                from warm_model import ADJUST
                attach_clock(net,adjust=ADJUST in data['critic_state_dict'])
            net.load_state_dict(data['critic_state_dict'],strict=True)
            row={}
            for age,(ids,obs) in self.frames.items():
                assert ids.tolist()==torch.where(length.cpu()>age)[0].tolist()
                active=lanes.cpu()[length.cpu()[lanes.cpu()]>age]
                if not len(active):
                    row[str(age)]=[]
                    continue
                take=torch.searchsorted(ids,active)
                assert torch.equal(ids[take],active)
                subset=obs[take]
                if clock:
                    subset=with_age(subset,torch.full((len(take),),age,dtype=torch.long))
                v=torch.cat([net(t) for t in subset.split(1024)])
                assert v.shape==(len(active),1) and torch.isfinite(v).all()
                row[str(age)]=v[:,0].tolist()
        return row
