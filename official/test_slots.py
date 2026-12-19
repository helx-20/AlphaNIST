from types import SimpleNamespace as NS
import torch
from slot_stats import snapshot

cells = torch.tensor([0,5,10,31,2,3,4,-1])
size = torch.tensor([1,0,50,1,0,0,0,0])
rates = torch.tensor([1.,0.,0.,.5,0.,0.,0.,0.])
monitor = NS(success_size=size, get_success_rate=rates.clone, success_buf=torch.zeros(8,50))
reset = NS(success_monitor=monitor, state_cell_indices=cells)
rows = snapshot(reset)
assert rows == [[3,2,1,.5],[1,1,0,.5]] + [[1,0,0,None]]*3
assert sum(n*(r or 0) for _,n,_,r in rows)/sum(row[1] for row in rows) == rates[size>0].mean().item()
