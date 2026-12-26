import torch
from action_match_check import check,analyze

n=4
z=dict(task=torch.arange(n),shared=torch.tensor([True,True,False,False]),ix=torch.arange(12).reshape(4,3),
       origins=torch.zeros(n,3,3),alive=torch.ones(n,9,dtype=torch.bool),
       state=torch.zeros(n,9,3,7),actions=torch.zeros(n,8,3,2))
z['alive'][2,1:]=False
z['actions'][2,1:,0,1]=1
z['actions'][0,1:,0,1]=1
z['state'][2:,1,0,0]=torch.tensor([12.,2.])
check(z)
d=analyze({k:v.numpy() for k,v in z.items()})
assert d['same_action']['pairs']['AB']['held'][1]==[1,1,2.,2.,2.]
assert d['same_action']['pairs']['AB']['action'][1]==[1,0,0.,0.,0.]
assert d['same_noise']['pairs']['AB']['action'][1][2]==.5
for key,idx,bad in [('alive',(2,4),True),('actions',(3,4,1,1),.7),('ix',(2,1),0),
                    ('state',(0,0,1,6),.1),('actions',(2,0,2,0),.9)]:
    q={k:t.clone() for k,t in z.items()}
    q[key][idx]=bad
    try: check(q)
    except AssertionError: continue
    raise RuntimeError(key)
print('matched state and action pairs, survivor filtering, mismatches ok')
