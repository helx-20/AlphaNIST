"""Keep all 96 ratio destinations, append only missing positive net-gain states."""
import torch
from cycle_rule import FULL,REF,Allocation
from cycle_price import COST
from cycle_expand import CAPS,Endpoints,linear_view
from cycle_expand import select as nested, columns as ratios

RULES=('top24','top48','top96','price24')


def columns(origin,pred):
    ratio=ratios(origin,pred)
    delta=pred[:,0]*origin.double().square()-COST*pred[:,1]
    return torch.cat((delta[:,None],ratio),dim=1)


def select(order,alive,score,estimate):
    assert score.shape==(FULL,2) and score.dtype==torch.float64
    torch._assert_async(torch.isfinite(score).all(),'score')
    orig=nested(order,alive,score[:,1:],estimate)
    pool=order[2*REF:]
    ix=pool[alive[pool]]
    top=ix[torch.argsort(score[ix,0],stable=True,descending=True)[:CAPS[0]]]
    positive=top[score[top,0]>0.]
    main=orig.source
    member=torch.zeros((FULL,len(RULES)),dtype=torch.bool,device=score.device)
    member[main,:3]=orig.use
    member[positive,3]=True
    extra=positive[~member[positive,2]].sort().values
    src=torch.cat((main,extra))
    dst=order[REF:REF+len(src)]
    assert len(src)<=min(len(ix),CAPS[-1]+CAPS[0])<=REF
    return Allocation(src,dst,member[src],len(ix),estimate[src])
