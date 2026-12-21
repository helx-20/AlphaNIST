"""Audit a counterfactual systematic draw on a complete loss-weighted update."""
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from coverage_report import check
from risk_coverage import FIELDS


def test(folder):
    n=4096
    ticks=64
    for seed in (66,67):
        counts=torch.zeros(3,8192,8,dtype=torch.long)
        counts[0,1,2:4]=2
        counts[1,2,2:4]=1
        counts[2,2,2:4]=1
        torch.save(dict(slots=dict(counts=counts,cells=torch.arange(8192))),folder/f'tree-{seed}.pt')
        rows=torch.tensor([[n*32,0,1,1,.5,.5,1],[n*32+1,0,1,1,.5,.5,0],
                           [n*32+2,2,2,1,1,1,1],[n*32+3,3,2,1,2,2,2]],dtype=torch.double)
        step=torch.tensor([[32*n,32*n,0],[32*n-1,32*n,1]])
        torch.save(dict(fields=list(FIELDS),loss=True,n=n,ticks=ticks,step_draws=step,rows=rows),
                   folder/f'coverage-tree-{seed}.pt')
    any_failure=dict(events=8,roots=6,slots=4,mass=8.)
    ledger=dict(failure_weights=dict(any=any_failure,safety=any_failure,timeout=dict(events=0,roots=0,slots=0,mass=0)))
    training=dict(all=dict(steps=ticks*2*n,failed_terminal_appearances=40),
                  draw_summary=dict(unique_terminals=8,absent_terminals=0,conditional_expected_one_epoch=8))
    training['tasks']=[dict(failed=f,failed_terminal_appearances=5*f) for f in (0,4,4,0,0)]
    d=check(folder,'tree',(66,67),ticks,True,ledger,training)
    assert d['actual_distinct_steps']==ticks*2*n and d['distinct_draw_steps']==ticks*2*n-2
    r=d['any']
    assert r['draw_hits']==6 and r['draw_roots']==6 and r['draw_slots']==4
    assert r['draw_duplicates']==2 and r['actual_unique']==8 and r['actual_roots']==6
    assert d['by_weight']['0.5']['draw_absent']==2
    # The same branch multipliers now straddle an initial ratio below and
    # above one. Group labels must remain unchanged after multiplication.
    for seed in (66,67):
        path=folder/f'tree-{seed}.pt'
        data=torch.load(path,weights_only=True)
        data.update(proposal={'mix':1/9,'period':8},p=torch.tensor([1.,.5,1.125]),q=torch.ones(3))
        torch.save(data,path)
        path=folder/f'coverage-tree-{seed}.pt'
        v=torch.load(path,weights_only=True)
        v['rows'][:,4:6]*=torch.tensor([.5,.5,1.125,1.125])[:,None]
        torch.save(v,path)
    any_failure['mass']=7.75
    result=check(folder,'tree',(66,67),ticks,True,ledger,training)
    assert result['by_weight']['0.5']['raw']==4 and result['by_weight']['2.0']['raw']==2
    assert result['by_weight']['2.0']['weighted_mass']==4.5
    path=folder/'coverage-tree-66.pt'
    corrupt=torch.load(path,weights_only=True)
    corrupt['rows'][0,1]=1.
    torch.save(corrupt,path)
    try:
        check(folder,'tree',(66,67),ticks,True,ledger,training)
    except AssertionError:
        pass
    else:
        raise AssertionError('lost common root')


if __name__=='__main__':
    torch.set_num_threads(1)
    with TemporaryDirectory() as d:
        test(Path(d))
    print('PASS')
