import torch
from slot_stats import rj_coverage

cells = torch.tensor([4,4,4,4,3,34])
counts = torch.zeros(2,6,dtype=torch.long)
slots = torch.tensor([0,0,0,1,2,4,5])
counts.scatter_add_(1,slots.expand(2,-1),torch.tensor([[1]*7,[1,1,0,0,1,1,0]]))
family = torch.zeros(7,5)
family[0,1:3] = torch.tensor([5,3])
family[6,1] = 1
rows = rj_coverage(cells, counts, family)
assert rows == [[4,3,2,3,2]] + [[0]*5]*5 + [[1,1,0,1,0]]
family[0,1] += 1
assert rj_coverage(cells, counts, family) is None
family[0,1] -= 1
counts[1,3] = 1
family[0,2] += 1
assert rj_coverage(cells, counts, family) is None
