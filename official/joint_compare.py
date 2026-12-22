"""Pair held-out evaluations after checking each training ledger and checkpoint."""
import json
from pathlib import Path
import sys
from matched import audit,compare,sha
from paired_causes import validation
from state_risk import load,check_disjoint
from joint_report import analyze
from joint_timing import diagnostics

# Argument order defines the direction of all matched changes.
ARMS={
    'loss':('JointLossStableA','jointA',2000,1000,'loss'),
    'extended':('JointLossStableA','jointA',2000,2000,'loss'),
    'draw':('JointDrawStableA','jointB',1000,1000,'draw'),
}


def verified(log,it,*,offset=0):
    assert offset in (0,1000) and it>53000+offset
    matches=[Path(s.split()[1]) for s in log.read_text().splitlines()
             if s.startswith('VERIFIED ') and int(s.split()[2])==(it-53000-offset)*32]
    p,=matches
    assert p.name==f'model_{it}.pt'
    return p


def compact(result):
    e=result['exposure']
    result['exposure']=dict(e)
    result['exposure']['ranks']=[{k:v for k,v in rank.items() if k!='slot_totals'} for rank in e['ranks']]
    return result


def run(bank,root,arms):
    assert tuple(arms) in (('loss',),('loss','extended'),('loss','draw'),('loss','extended','draw'))
    prior=json.loads(Path(__file__).with_name('target20.json').read_text())
    start=Path(Path('stable.path').read_text().strip())
    paths=[start,verified(Path('TargetControlStableA.log'),54000)]
    keys=['valid-53000','TargetControlStableA-54000']
    names=['start','control']
    banks=[load(root/'runA'/f'catalog-{s}.pt') for s in (66,67)]
    test=load(bank/'bank.pt')
    check_disjoint(*banks)
    for b in banks:
        check_disjoint(b,test)
    results={}
    for arm in arms:
        stem,sub,planned,n,reduction=ARMS[arm]
        folder=root/sub
        log=Path(stem+'.log')
        it=53000+n
        model=verified(log,it)
        row=analyze(log,folder,planned,n,reduction)
        assert row['model']==sha(model) and row['start']==sha(start)
        assert row['initial_lr']==prior['training']['control']['initial_lr']
        for j,seed in enumerate((66,67)):
            item=row['exposure']['ranks'][j]
            assert item['bank']==prior['exposure']['control']['ranks'][j]['bank']
            if 'loss' in results:
                old=results['loss']['exposure']['ranks'][j]
                assert item['proposal']['sha']==old['proposal']['sha']
                assert item['material']==old['material'] and item['initial']==old['initial']
                if arm=='extended':
                    assert item['draw']['total']>old['draw']['total']
                    # Captured terminals and the exact systematic counterfactual for
                    # the first half must be byte-for-byte unchanged.
                    import torch
                    name=f'coverage-tree-{seed}.pt'
                    first=load(folder/'half'/name)
                    final=load(folder/name)
                    assert torch.equal(first['rows'],final['rows'][:len(first['rows'])])
                    assert torch.equal(first['step_draws'],final['step_draws'][:1000])
        results[arm]=compact(row)
        paths.append(model)
        keys.append(f'{stem}-{it}')
        names.append(arm)
    digest,stats,ys,slots=audit(bank,paths,keys)
    assert digest==prior['bank']
    for key in keys[:2]:
        assert stats[key]==prior['stats'][key]
    pairs={name+'_minus_'+names[j]:compare(ys[j],ys[i],slots) for i,name in enumerate(names) for j in range(i)}
    assert pairs['control_minus_start']==prior['pairs']['control_minus_start']
    causes=validation(bank,keys,names,ys,slots,pairs)
    timing=diagnostics(bank,keys,names,ys,slots,pairs)
    for name,key in zip(names,keys,strict=True):
        v=timing['models'][name]
        tasks=stats[key]['tasks'].values()
        assert v['with_contact']['episodes']==sum(t['contact'] for t in tasks)
        assert v['timeout']['episodes']==sum(t['timeout_only'] for t in tasks)
        assert v['safety']['episodes']+v['timeout']['episodes']==v['all_failed']['episodes']
    return dict(bank=digest,keys=dict(zip(names,keys,strict=True)),stats=stats,pairs=pairs,
                validation_causes=causes,validation_timing=timing,training=results)


if __name__=='__main__':
    import torch
    torch.set_num_threads(2)
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3:]),indent=2,allow_nan=False))
