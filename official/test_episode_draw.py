"""Equal episode counts, valid time indices, tied labels and fixed-seed behavior."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from episode_draw import sample_steps,moments,EpisodeDraw
from state_risk import fit

def test(path):
    lengths=torch.tensor([1,3,20,62,63,64,170,375,3,1,9])
    rng=torch.Generator().manual_seed(8)
    y=torch.arange(len(lengths)).remainder(3).repeat_interleave(lengths)
    x=torch.randn(len(y),294,generator=rng)
    index=sample_steps(lengths,63,rng)
    assert index.numel()==len(lengths)*63
    pos=0
    for n,ids in zip(lengths.tolist(),index.view(-1,63),strict=True):
        c=torch.bincount(ids-pos,minlength=n)
        assert len(c)==n and c.min()==63//n and c.max()==(63+n-1)//n
        pos+=n
    assert pos==len(y)
    a,b=moments(x,index,chunk=31)
    sd,mu=torch.std_mean(x[index],dim=0)
    torch.testing.assert_close(a,sd)
    torch.testing.assert_close(b,mu)
    (path/'index.json').write_text(json.dumps(dict(trials=[dict(length=lengths.tolist())])))
    draw=EpisodeDraw([path],y)
    before=torch.get_rng_state()
    first=draw.draw(1)
    second=draw.draw(2)
    assert torch.equal(before,torch.get_rng_state())
    assert not torch.equal(first,second)
    assert torch.equal(EpisodeDraw([path],y).draw(1),first)
    assert draw.meta['steps_per_epoch']==[252,252,189]
    assert draw.meta['distinct_per_epoch']==sum(min(i,63) for i in lengths)
    assert draw.meta['short_by_class']==[3,2,2]
    # Ensure the optional optimizer path uses the sampled first-draw features.
    run=EpisodeDraw([path],y)
    net,epoch,curve=fit((x,y),(x,2-y),{},outputs=3,sampling=run)
    assert len(run.meta['epoch_index_sha'])==len(curve)>=7
    torch.testing.assert_close(net.mu,x[first].mean(0))
    torch.testing.assert_close(net.sd,x[first].std(0))


if __name__=='__main__':
    torch.set_num_threads(1)
    with TemporaryDirectory() as folder:
        test(Path(folder))
    print('PASS')
