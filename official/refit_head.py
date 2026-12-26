"""A second conditional mean fit. The original head and risk encoder are never modified."""
from pathlib import Path
from hashlib import sha256
import torch
from fork_head import representation,predict_xy

SOURCES=('dd0ef513e50afee2005b84e8123e8dbb66d664e358b9dfb8cda5bf5157351d76',
         '8e7279fb309ce6fc32aa634cce1cef92cd5a88a996d6f436ce3225bba97a0197')
OLD='5406e5f6c51e495ad84f4f2f44bd293fb864b4ebdfaddc02a57ede61c95bf605'
BATCHES=((8000,8256),(9000,9512))
CUTOFF=(8192,9384)
PRICE=89.64052278119091


def extend(features,age):
    assert features.shape==(len(age),267) and age.ndim==1
    out=features.clone()
    t=age.to(torch.float32).clamp(8,128)/128.
    out[:,-5]=t
    out[:,-4]=t.square()
    return out


def fields(net,x,v,age):
    return extend(representation(net,x,v,age),age)


def scores(old,new,x,v,age,weight,*,observe=None):
    """Evaluate both heads from exactly the same frozen activations."""
    u=representation(old['model'],x,v,age)
    a=predict_xy(old['params'],u)
    b=predict_xy(new['params'],extend(u,age))
    if observe is not None:
        # Detach a compact copy of the existing three probabilities. This is never a decision input.
        observe.update(risk81=u[:,256:259].float().cpu().contiguous(),value81=v.detach().cpu().clone())
    pred=torch.stack((a,b),dim=1)
    w=weight.double()
    torch._assert_async(((w>0.)&(w<2.097)).all(),'bad old-law weight')
    return pred,pred[:,:,0]*w[:,None].square()-PRICE*pred[:,:,1]


def load_refit(file,digest,old,device):
    file=Path(file)
    assert sha256(file.read_bytes()).hexdigest()==digest
    record=torch.load(file,map_location=device,weights_only=True)
    assert sha256(file.read_bytes()).hexdigest()==digest
    assert record['version']==2 and record['old']==OLD and record['label']=='suffix'
    assert tuple(record['sources'])==SOURCES and record['blocks']==BATCHES
    assert all(record[k]==old[k] for k in ('actor','law','risk','nets','pin'))
    assert set(record['params'])==set(old['params'])
    for k,v in record['params'].items():
        assert v.shape==old['params'][k].shape and v.dtype==torch.double and torch.isfinite(v).all()
    assert (record['params']['sd']>0.).all() and (record['params']['scale']>0.).all()
    return record
