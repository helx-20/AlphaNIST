"""Aggregate first-action and short contact failures at rank-local initial slots."""
import numpy as np
import torch

SLOT_FIELDS=('steps','completed','failed','safety','contact','contact_on_first','contact_in_five','failed_in_five')
GROUPS=('branch','ordinary','low_survivor')


class SlotAudit:
    def __init__(self,cells,tags):
        self.cells=cells.long().clone()
        self.tags=list(tags)
        self.counts=torch.zeros((3*len(cells),len(SLOT_FIELDS)),device=cells.device,dtype=torch.long)

    def add(self,slots,task,w,age,done,failed,safety,contact):
        torch._assert_async(((slots>=0)&(slots<len(self.cells))).all(),'unassigned slot')
        torch._assert_async((task==self.cells[slots]%5).all(),'wrong task for slot')
        group=(w>=1).long()+(w==2).long()
        values=torch.stack((torch.ones_like(done),done,failed,safety,contact,
                            contact&(age==0),contact&(age<5),failed&(age<5)),1)
        self.counts.index_add_(0,slots.long()+len(self.cells)*group,values.long())

    def data(self):
        return dict(cells=self.cells.cpu(),tags=self.tags,fields=list(SLOT_FIELDS),
                    counts=self.counts.view(3,len(self.cells),-1).cpu())


def summarize_slots(data,rank):
    assert data['fields']==list(SLOT_FIELDS)
    cells=data['cells'].numpy()
    v=data['counts'].numpy()
    assert v.shape==(3,len(cells),len(SLOT_FIELDS)) and (v>=0).all()
    assert ((0<=cells)&(cells<5*len(data['tags']))).all()
    for left,right in ((1,0),(2,1),(3,2),(4,3),(5,6),(6,4),(6,7),(7,2)):
        assert (v[:,:,left]<=v[:,:,right]).all()
    assert not v[[0,2],:,5].any()  # splitting an age-zero reset is ineligible
    groups=np.stack([v[:,cells%5==j,:3].sum(1) for j in range(5)],1)
    total=v.sum(0)
    def counts(z):
        return dict(zip(SLOT_FIELDS,map(int,z),strict=True))
    def one(mask):
        ids=np.where(mask)[0]
        ids=ids[np.argsort(-total[ids,2],kind='stable')]
        f=total[ids,2]
        c=counts(total[ids].sum(0))
        c.update(available=len(ids),seen=int((total[ids,0]>0).sum()),failed_slots=int((f>0).sum()),
                 repeated_slots=int((f>1).sum()),top_five_failures=int(f[:5].sum()),
                 top_one_percent_failures=int(f[:max(1,int(np.ceil(len(ids)*.01)))].sum()),
                 largest=[dict(rank=rank,slot=int(i),tag=data['tags'][int(cells[i])//5],
                               failed_by_group=dict(zip(GROUPS,map(int,v[:,i,2]),strict=True)),
                               **counts(total[i])) for i in ids[:5] if total[i,2]])
        return c
    return groups,dict(all=one(cells>=0),by_task=[one(cells%5==j) for j in range(5)],
                       gear_by_label={tag:counts(total[cells==5*j].sum(0)) for j,tag in enumerate(data['tags'])},
                       gear_by_group={name:counts(v[j,cells%5==0].sum(0)) for j,name in enumerate(GROUPS)})
