"""Reproduce epoch one exactly, inspect validation CE more often. No diagnostic data."""
from pathlib import Path
import json
import sys
import torch
from state_risk import Risk, load, digest, read, predict


def run(prefix):
    torch.set_num_threads(4)
    prior=load(prefix.with_suffix('.pt'))
    summary=prior['summary']
    splits=[]
    for i,name in enumerate(('train','valid')):
        folder=prefix.with_name(prefix.name+'-'+name)
        assert digest(folder/'bank.pt')==summary['banks'][i]
        splits.append(read(folder,summary['sha']))
    x,y=splits[0][:2]
    v,w=splits[1][:2]
    torch.manual_seed(summary['seed'])
    net=Risk()
    sd,mu=torch.std_mean(x,dim=0)
    net.mu.copy_(mu)
    net.sd.copy_(sd.clamp_min(1e-5))
    opt=torch.optim.Adam(net.parameters(),lr=.0005)
    ce=torch.nn.CrossEntropyLoss()
    updates=torch.randperm(len(y)).split(2048)
    losses={}
    for step,indices in enumerate(updates,1):
        loss=ce(net(x[indices]),y[indices])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step%50==0 or step==len(updates):
            losses[step]=float(ce(predict(net,v),w))
            print(step,losses[step],flush=True)
    assert abs(losses[len(updates)]-summary['valid_ce'][0])<1e-6
    if summary['epoch']==1:
        for key,val in net.state_dict().items():
            torch.testing.assert_close(val,prior['model'][key])
    with prefix.with_suffix('.first.json').open('x') as f:
        json.dump(dict(losses=losses,best=min(losses,key=losses.get)),f,indent=2,allow_nan=False)


if __name__=='__main__':
    run(Path(sys.argv[1]))
