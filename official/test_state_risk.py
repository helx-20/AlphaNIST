import torch
from state_risk import Risk, features, auc, restore

torch.set_num_threads(2)
torch.manual_seed(731)
tables=(torch.rand(20,256,3),torch.rand(20,256,3),torch.rand(256,3),torch.randint(0,11,(256,)))
poses=torch.rand(8,14,7)
poses[:,:,3:]=torch.nn.functional.normalize(poses[:,:,3:],dim=2)
ids=torch.arange(8)
policy=torch.randn(8,150)
x=features(policy,tables,ids,poses)
expected=restore(tables,(ids,poses)).view(8,768,3)[:,::16].flatten(1)
torch.testing.assert_close(x[:,150:],expected)
assert torch.equal(x[:,:150],policy) and Risk()(x).shape==(8,2)
labels=torch.tensor([0,0,1,1])
assert auc(labels,torch.tensor([0.,1.,1.,2.]))==.875
assert auc(labels,torch.zeros(4))==.5
assert auc(labels,labels.float())==1.
assert auc(labels,1.-labels.float())==0.
assert auc(labels*0,labels.float()) is None

from state_risk import task_metrics
m=torch.tensor([6,6,6,6,19,19,19,19])
t=torch.tensor([0,20,0,20,0,20,0,20])
y=labels.repeat(2)
p=torch.cat((labels.float(),1-labels.float()))
result=task_metrics(y,p,t,m)
assert result['start']['gear_mesh_large']['auc']==1
assert result['start']['rj45']['auc']==0
assert result['start']['rj45']['fail']==1
assert result['step40']['rj45']['auc'] is None
