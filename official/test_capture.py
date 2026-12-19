import torch
from capture import pack

frames = [(torch.tensor([[float(t)], [float('nan')], [10.+t], [20.+t]]),
           torch.tensor([4,0,3,2]),torch.ones(4,3,7)) for t in range(4)]
row = dict(lane=[0,2,3],length=[1,3,2],task=[4,3,2],
           flags=['abnormal','assembly_contact_force','oob','success','time_out'],
           outcome=[[0,0,0,1,1],[1,0,0,1,0],[0,0,0,0,1]])
data = pack(frames,row)
assert data['offsets'].tolist()==[0,1,4,6]
assert data['policy'].flatten().tolist()==[0,10,11,12,20,21]
assert data['step_failed'].tolist()==[False,True,True,True,True,True]
assert data['failed'].tolist()==[False,True,True]
