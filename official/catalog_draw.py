"""Keep raw random variates cached and use the proposal in force at the original reset."""
import torch
from flow_draw import Evolving
from pool_catalog import WIDTH


class Adaptive(Evolving):
    def change(self,tick,risk):
        difference=super().change(tick,risk)
        self.ends=torch.tensor(self.at,dtype=torch.long,device=self.p.device)
        return difference

    def mass(self,slots,roots,width=WIDTH):
        if not self.at:
            return self.ratio[slots]
        version=torch.bucketize(roots//width,self.ends,right=False)
        return self.ratios[version,slots]
