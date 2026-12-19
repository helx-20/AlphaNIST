import numpy as np
import warp as wp
from priority import PriorityScore, BalancedVariantScore
from isaaclab_tasks.contrib.nist.utils.variant_sampling import BalancedVariantScoreCfg
from isaaclab.utils import instantiate

wp.init()
cells = np.repeat(np.arange(35,dtype=np.int64), np.arange(1,36))
cfg = BalancedVariantScoreCfg().replace(class_type=PriorityScore).replace(num_variants=5,num_labels=7)
custom = instantiate(cfg)
assert isinstance(custom, PriorityScore)
for rates in (np.zeros(len(cells)), np.linspace(0,1,len(cells)), np.ones(len(cells))):
    metrics = dict(cell_indices=wp.array(cells,device="cpu"),
                   monitor_success_rate=wp.array(rates.astype(np.float32),device="cpu"))
    def run(obj):
        out = wp.empty(len(cells), dtype=float, device="cpu")
        obj.score(metrics,out)
        return out.numpy().copy()
    a,b = run(BalancedVariantScore(cfg)),run(custom)
    assert (b>0).all()
    np.testing.assert_allclose(b,a*np.where(cells%5==4,2.,.75),rtol=1e-5)
    np.testing.assert_allclose(np.bincount(cells%5,weights=b),[.15]*4+[.4],atol=1e-5)
print('PASS')
