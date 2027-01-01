"""Reproduce the 84k training entry, increasing only fresh data for the four-collector case."""
import sys
from pathlib import Path
from clean_build import build,digest


def construct(root,out,ranks):
    assert ranks in (2,4)
    build(root,out)
    d=2*ranks
    def sub(f,old,new,expected=1):
        path=out/f
        text=path.read_text()
        assert text.count(old)==expected,(f,old,text.count(old))
        text=text.replace(old,new)
        compile(text,str(path),'exec')
        path.write_text(text)
    for f in ('global_quota.py','global_draw.py'):
        body=Path(__file__).with_name(f).read_text()
        compile(body,f,'exec')
        (out/f).write_text(body)
    for f in ('pool_runtime.py','search_trial.py'):
        sub(f,'dist.get_world_size()==2','dist.get_world_size()=='+str(ranks))
    if ranks==4:
        sub('search_trial.py','return self.first,self.first+1','return tuple(range(self.first,self.first+4))')
        # The second pair repeats the two original material panels in their original proportions.
        sub('pool_runtime.py',"self.bank['materials'][dist.get_rank()]","self.bank['materials'][dist.get_rank()%2]")
        sub('pool_runtime.py','SEEDS[dist.get_rank()]','SEEDS[dist.get_rank()%2]')
        sub('pool_runtime.py',"trial.seeds.index(seed)]-y","trial.seeds.index(seed)%2]-y")
    sub('pool_runtime.py','        self.material=material[\'material\']',
        "        self.material=material['material']\n        event('GLOBAL_MATERIAL',self.seed,material['seed'],self.material)")
    sub('commit_guard.py','''        with (target.folder/f'four-{int(raw.cfg.seed)}.pt').open('xb') as f:
            torch.save(dict(tick=ticks,summary={i+1:x.cpu() for i,x in enumerate(draws.ledger) if x is not None}),f)''',
        f"""        with (target.folder/f'global-{{int(raw.cfg.seed)}}.pt').open('xb') as f:
            torch.save(dict(tick=ticks,ranks={ranks},stats=torch.stack(draws.ledger).cpu()),f)""")
    # Count all 20 minibatches, including fractional passes over the four-rank full pool.
    cov='risk_coverage.py'
    (out/cov).write_bytes((root/'reachgrowplain84v1'/cov).read_bytes())
    assert digest((out/cov).read_bytes())=="a04f240871f42b277377270027f198bb94f34b7d02fd5e33efdc9ced93ed5c9e"
    sub(cov,'(counts[:,1]==n).all() and (counts[:,0]<=n).all()',
        f'(counts[:,1]==n*20//{d}).all() and (counts[:,0]==n).all()')
    f='risk_draw.py'
    sub(f,'''        from clean_four import resample
        assert self.loss and num_mini_batches==4 and num_epochs==5
        idx,normalized=resample(self,order,w.flatten())
        drawn=idx''',f'''        from global_draw import organize
        assert self.loss and num_mini_batches==4 and num_epochs==5
        idx,normalized=organize(self,order,w.flatten(),{ranks})
        size=n//{d}
        assert idx.shape==(20*size,)
        drawn=idx''')
    sub(f,'torch.stack((torch.ones_like(fail),fail),1)*num_epochs','torch.stack((torch.ones_like(fail),fail),1)')
    sub(f,'expected=(4*w.flatten()[self.failed.flatten()]/normalized[self.failed.flatten()]).sum()/4',
        f'expected=({20/d}*w.flatten()[self.failed.flatten()]/normalized[self.failed.flatten()]).sum()')
    sub(f,'fail.sum()*num_epochs,unique,expected','fail.sum(),unique,expected')
    sub(f,'# Match the installed runner: reuse one index sequence across all epochs.',
        '# One column of the layout per minibatch, and one complete traversal of all columns.')
    sub(f,'for _ in range(num_epochs):','for epoch in range(num_epochs):')
    sub(f,'sel=idx[j*n//num_mini_batches:(j+1)*n//num_mini_batches]',
        'sel=idx[(epoch*4+j)*size:(epoch*4+j+1)*size]')
    sub(f,'self.total+=n*num_epochs','self.total+=20*size')


if __name__=='__main__':
    construct(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
