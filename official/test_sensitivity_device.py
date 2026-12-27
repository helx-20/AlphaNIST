"""On-machine smoke run. Pilot records only. Does not read fitted weights or either holdout."""
import sys
from pathlib import Path
import torch
from sensitivity_read import WIDTH
from sensitivity_model import (from_shard,batch_index,distributions,risk,standardized,features,
                               targets,predict,network,MODELS)
from sensitivity_fit import learn,setup
from sensitivity_eval import account


def smoke(part,root,base,law):
    assert part in ('pilot','local')
    dev=torch.device('cuda:0')
    setup(dev,880100)
    ix,_=batch_index(Path.cwd(),part)
    cdf=distributions(root,law,dev)
    norms=None
    for j,rec in enumerate(ix['records']):
        item=from_shard(base,part,rec,dev,cdf)
        raw=item['data']
        pre=raw[:,:161]
        age=item['age']
        task=item['task'][item['lane']]
        if norms is None:
            x=features(pre,age,task)
            norms=torch.stack((x.mean(0),x.std(0).clamp_min(1.e-5)))
        a=standardized(pre,age,task,norms)
        c=standardized(pre[:16384].cpu(),age[:16384].cpu(),task[:16384].cpu(),norms.cpu())
        assert float((a[:len(c)].cpu()-c).abs().max())<=.005
        p=risk(pre)
        y=item['fail'][item['lane']]
        weights,_,steps=learn(1,dev,881111,[len(a)],lambda u,v:(a,p,y),hyper=(1,.001))
        pred=predict(network(weights,1,dev),a,p)
        residual=targets(pred,y,item['left'])
        for width in (8,44):
            labels=torch.cat([raw[:,161:],residual[:,1:2]],1)
            weights,_,b_steps=learn(width,dev,881112,[len(a)],lambda u,v:(a,p,labels),
                                    'coefficient',hyper=(1,.001))
            assert steps==b_steps
            b=predict(network(weights,width,dev),a,p)
            h=(b[:,:8]*raw[:,161:]).sum(1)
            v=(b[:,:8].double()**2).sum(1)
            values=[item['length'],item['fail'].double(),item['weight'].double(),item['task'],
                    p.double(),pred.double(),h.double(),v]
            data=account(*(t.cpu().numpy() for t in values),rec['seed'])
            assert data['n']==WIDTH and data['steps']==len(a)
        print('CHECKED',rec['i'],rec['rank'],len(a),steps,flush=True)
    print('SMOKE_OK',part,torch.cuda.max_memory_allocated(dev))


if __name__=='__main__':
    smoke(sys.argv[1],*(Path(v) for v in sys.argv[2:]))
