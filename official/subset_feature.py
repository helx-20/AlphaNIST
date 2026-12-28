from balance_feature import basis
from energy_feature import Power
from subset_config import RANK
import torch


class Wide(Power):
    def __init__(self,actor,r=RANK):
        super().__init__(actor)
        self.r=r

    @torch.no_grad()
    def at(self,m,dy):
        x=self.parts[m][0]
        x=torch.cat((x,x.new_ones((x.shape[0],1))),1)
        assert len(x)==len(dy) and dy.shape[1]==m.out_features
        if m not in self.basis:
            v=basis(x*dy.norm(dim=1,keepdim=True),257 if m.out_features==8 else self.r)
            u=basis(dy*x.norm(dim=1,keepdim=True),self.r)
            self.basis[m]=u,v
        u,v=self.basis[m]
        return ((dy@u).unsqueeze(2)*(x@v).unsqueeze(1)).flatten(1)

@torch.no_grad()
def kernel(z,device):
    """Dot products only for the offline selection step. Keep original matmul mode for PPO."""
    a=z.to(device,copy=True)
    a.sub_(a.mean(0))
    old=torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision('highest')
        mat=(a@a.T).cpu()
    finally:
        torch.set_float32_matmul_precision(old)
    assert old==torch.get_float32_matmul_precision()
    # Both triangles are used for independent incremental checks.
    if not torch.equal(mat,mat.T):
        mat=(mat+mat.T)*.5
    return mat.numpy()
