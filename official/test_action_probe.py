import torch
from action_probe import couple


def run():
    torch.manual_seed(8523)
    a = torch.randn(17,8)
    ids = torch.arange(12).view(4,3)
    widths = torch.tensor([0,1,4,8])
    for i in range(10):
        for v in range(8):
            live = torch.as_tensor([bool(v & (1<<k)) for k in range(3)]).expand(4,-1)
            changed,ab,bc=couple(a,ids,torch.full_like(widths,i),widths,live)
            ref=a.clone()
            for j,(x,y,z) in enumerate(ids):
                if i<widths[j] and v&6==6:ref[z]=a[y]
                if i>=widths[j] and v&3==3:ref[y]=a[x]
            assert torch.equal(changed,ref)
            assert not (ab & bc).any()
    print('80 matched noise tests passed')


if __name__=='__main__':
    run()
