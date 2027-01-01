"""Recompute on small dense vectors before admitting any original run."""
import torch
import numpy as np
import clean_shadow_pack as p
from clean_shadow_stats import compute
from test_clean_shadow_stats import slow

p.WIDTH=17
x=torch.randn(7,2,6,2,17,generator=torch.Generator().manual_seed(973))
r=p.combine(x)
y=compute(np.asarray(r['gram']),np.asarray(r['within']))
actual=slow(x.double().permute(3,0,2,1,4).numpy())
np.testing.assert_allclose(y,actual,rtol=1.e-12,atol=1.e-13)
print('SHADOW_PACK',list(y.shape))
