"""Exercise Warp scores, partial resets and realized selection ratios on CPU."""
from types import SimpleNamespace
import torch
import warp as wp
from isaaclab.envs.reset import ResetStateSampler,ResetStateSamplerCfg
from isaaclab_tasks.contrib.nist.utils.variant_sampling import BalancedVariantScoreCfg
from priority import PriorityScore
from risk_start import attach,high_risk,mix

torch.manual_seed(19)
cells=torch.arange(350)%35
rates=torch.rand(350)
cfg=ResetStateSamplerCfg(uniform_weight=0.,scores=[
    BalancedVariantScoreCfg(class_type=PriorityScore,num_variants=5,num_labels=7)])
s=ResetStateSampler(cfg,128,350,'cpu',metrics={'monitor_success_rate':rates,'cell_indices':cells})
s.reset()
acc=SimpleNamespace(_sampler=s,sampled_slots=s.state_ids.torch.clone())
tasks,high=high_risk(cells,torch.rand(350))
attach(acc,tasks,high,wp.to_torch)
base_sampler=ResetStateSampler(cfg,128,350,'cpu',metrics={'monitor_success_rate':rates,'cell_indices':cells})
expected=torch.ones(128)
for ids in [torch.arange(128),torch.arange(2,110,2),torch.tensor([6,10,55])]:
    rates.uniform_()
    base_sampler.reset(env_ids=ids)
    p=base_sampler.probabilities.torch
    q,w=mix(p,tasks,high)
    s.reset(env_ids=ids)
    torch.testing.assert_close(s.probabilities.torch,q,rtol=2e-5,atol=1e-8)
    expected[ids]=w[s.state_ids.torch[ids]]
    torch.testing.assert_close(acc.episode_ratio,expected)
print('PASS')
