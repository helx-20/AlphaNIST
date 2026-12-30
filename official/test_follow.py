"""Counts, scope, pairing, and delivery of stop-on-first-termination rollouts."""
import torch,sys
from pathlib import Path
from follow_replay import grid,stream,DESIGN,digest,LANES,BASE,CONTROL,GUARD
from guard import limits,execute


def verify(root):
    p=root/'case120switch'/'designa.pt'
    assert digest(p)==DESIGN
    assert digest(BASE/'guard.py')==GUARD and digest(BASE/'envelope_replay.py')==CONTROL
    d=torch.load(p,map_location='cpu',weights_only=True)
    a=list(stream(d,'formal'))
    assert len(a)==18 and len(list(stream(d,'pilot')))==4
    groups={}
    for tag,j,k,kk,ix,seed in a:
        assert kk.unique().numel()==len(kk)
        assert torch.equal(kk//512,d['cells'][ix]%5)
        if tag=='scale':
            assert len(kk)==960 and 120975+j==seed
            assert torch.equal(torch.unique(ix,return_counts=True)[1],torch.full((20,),48))
        else:
            assert len(kk)==512 and seed==120977+4*j+k
            assert torch.equal(a[10+k][3]==a[14+k][3],torch.zeros(512,dtype=torch.bool))
            act=grid(k,limits('cpu',.9))
            assert torch.equal(execute(act,limits('cpu',.9)),act) and torch.equal(act[:256],act[256:])
            groups.setdefault(j,[]).append(act[:256])
    union=[torch.cat(z) for z in groups.values()]
    assert torch.equal(*union) and len(torch.unique(union[0],dim=0))==1024
    assert sum(len(x[3]) for x in a)==13696
    print('PASS 18 groups 13696 trajectories 1024 unique nonzero commands in both replicas')


if __name__=='__main__':
    torch.set_num_threads(2)
    verify(Path(sys.argv[1]))
