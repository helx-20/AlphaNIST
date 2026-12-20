import torch
from risk_window import RiskWindow,report

a=RiskWindow('cpu')
a.add(torch.tensor([0,5,9,4]),torch.tensor([.5,2.,1.,1.]),
      torch.tensor([True,True,False,True]),torch.tensor([False,True,False,False]))
r=report(a.sums.tolist(),a.minimum.tolist())
assert r[0]['raw10k']==5000 and r[0]['weighted10k']==2500 and r[0]['normalized10k']==2000
assert r[0]['min_w']==.5 and r[0]['done_ess']==6.25/4.25
assert r[1]['step_ess'] is None and r[1]['min_w'] is None
assert r[4]['step_ess']==2 and r[4]['done_ess']==1 and r[4]['raw10k']==5000
a.flush(3200,False,False)
assert not a.sums.any() and a.minimum.isinf().all()
print('PASS')
support=torch.tensor([False,True,True,False])
a=RiskWindow('cpu',support)
a.add(torch.tensor([0,5,9,4]),torch.ones(4),torch.tensor([True,True,False,True]),
      torch.tensor([False,True,False,False]),torch.tensor([0,1,2,3]))
assert a.groups[[0,4,5,9]].tolist()==[[1,1,1],[1,1,1],[1,1,0],[1,0,0]]
a.flush(3200,False,True)
assert not a.groups.any()
