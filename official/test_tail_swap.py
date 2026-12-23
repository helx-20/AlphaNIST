"""The actor and its normalization are held fixed when replacing the scale."""
import numpy as np
import torch
from tail_swap import swap,compare,PAIR,STD,identical


def run():
    left={'b':torch.tensor([1.,-0.]),STD:torch.ones(8),'count':torch.tensor(7)}
    right={'b':torch.tensor([3.,0.]),STD:torch.arange(1.,9.),'count':torch.tensor(8)}
    a=swap(left,right)
    assert identical(a['b'],left['b']) and identical(a['count'],left['count'])
    assert identical(a[STD],right[STD])
    a['b'][0]=4
    a[STD][0]=7
    assert left['b'][0]==1 and right[STD][0]==1
    try:
        swap(left,{**right,STD:torch.zeros(8)})
    except AssertionError:
        pass
    else:
        raise AssertionError('nonpositive scale')
    ids=np.broadcast_to(np.arange(100)//2,(5,5,100))
    def trial(ok):
        label=np.where(ids<ok,0,2)
        return np.stack([label,np.where(label,375,83)])
    panel={key:trial(n) for key,n in zip(PAIR,(40,30,37,34),strict=True)}
    totals,out=compare(panel,ids,100)
    assert totals['endzero']['clean']==2000 and totals['endbonus']['clean']==1500
    expected=dict(native=10,actor_at_off_std=6,actor_at_on_std=7,
                  std_at_off_actor=3,std_at_on_actor=4,interaction=-1)
    assert expected=={k:v['clean']['net']//50 for k,v in out.items()}
    assert out['interaction']['clean']['net']==-50
    assert out['native']['transition'][2][0]==500


if __name__=='__main__':
    run()
    print('TAIL_SWAP_OK')
