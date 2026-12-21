"""Check dual training catalogs, draw ledgers, raw outcomes, PPO and validation pairing."""
import sys
import json
from pathlib import Path
import numpy as np
import torch
from adaptive_reset import high_risk
from balanced_report import account
from paired_causes import validation
from draw_report import summarize
from dual_report import training
from matched import audit,compare,sha
from state_risk import load,check_disjoint
from target_reset import probabilities
from tree_slots import summarize_slots
from tree_report import check as check_tree
from failure_mass import from_counts
from coverage_report import check as audit_coverage

MODES=('control','tree','guided')


def rank(root,mode,seed,ticks,*,joint_folder=None,plan_updates=None):
    folder=joint_folder or root
    path=folder/f'{mode}-{seed}.pt'
    catalog=root/f'catalog-{seed}.pt'
    record=load(path)
    ref=load(catalog)
    baseline=load(root/f'control-{seed}.pt')
    assert record['mode']==mode and record['seed']==seed==ref['seed']
    assert record['ticks']==ticks
    assert baseline['ticks']==(min(ticks,32000) if joint_folder else ticks)
    assert record['bank']==sha(catalog)==baseline['bank']
    assert record['material']==ref['material']==baseline['material']
    cells=ref['cells']
    data=record['slots']
    assert torch.equal(cells,data['cells']) and data['tags']==ref['info']['tags']
    task,high=high_risk(cells,ref['scores'])
    torch.testing.assert_close(high,ref['high'])
    if joint_folder:
        assert mode=='tree' and plan_updates in (36,1000,2000)
        mask=root/f'proposal-{seed}.pt'
        proposal=load(mask)
        meta=record['proposal']
        assert proposal['bank']==record['bank'] and sha(mask)==meta['sha']
        assert proposal['model']==meta['model']==sha(root.parents[1]/'rollouts/StableEqual20.pt')
        assert meta['period']==8 and meta['mix']==1/9
        _,high=high_risk(cells,proposal['scores'])
        torch.testing.assert_close(high,proposal['high'])
        p,q=probabilities(cells,high,mix=meta['mix'])
    else:
        assert record.get('proposal') is None
        p,q=probabilities(cells,ref['high'] if mode=='guided' else None)
    for name,v in [('p',p),('q',q)]:
        torch.testing.assert_close(record[name],v,rtol=1e-11,atol=1e-13)
    first=record['first'].long()
    assert first.shape==(4096,) and ((first>=0)&(first<len(cells))).all()
    assert torch.equal(task[first],task[baseline['first'].long()])
    if mode!='guided' and not joint_folder:
        assert torch.equal(first,baseline['first']) and record['initial']==baseline['initial']
    held=record['draws']
    assert (held>=torch.bincount(first,minlength=len(cells))).all()
    info=record['draw_summary']
    assert info['seed']==seed+760000
    assert int(held.sum())==info['total']==len(first)+int(data['counts'][:,:,1].sum())
    by_task=lambda arr:torch.zeros(5,dtype=arr.dtype).scatter_add_(0,task,arr)
    assert info['draws']==by_task(held).tolist()
    assert info['slots']==by_task(torch.ones_like(held)).tolist()
    assert info['unique']==by_task((held>0).long()).tolist()
    w=p/q
    np.testing.assert_allclose(info['weighted_draws'],by_task(w*held).numpy(),rtol=1e-10)
    reset_mass=float((w*held).sum())
    reset_squares=float((w.square()*held).sum())
    assert abs(info['reset_ess']-reset_mass**2/reset_squares)<1e-5
    assert abs(info['expected_relative_ess']-1/float((w.square()*q).sum()))<1e-10
    assert abs(info['max_w']-w.max().item())<1e-8 and abs(info['min_w']-w.min().item())<1e-8
    groups,slot_summary=summarize_slots(data,seed%2)
    raw=data['counts'].sum(0)
    assert len(cells)==8192 and int(raw[:,0].sum())==ticks*4096
    if mode=='tree':
        stored=load(folder/f'tree-{plan_updates or ticks//32}-{seed%2}.pt')['slot_totals']
        assert torch.equal(data['counts'],stored['counts']) and torch.equal(cells,stored['cells'])
    else:
        assert not data['counts'][[0,2]].any()
        # Trials are neither killed nor copied in the other arms.
        assert (held>=raw[:,1]).all() and int((held-raw[:,1]).sum())==4096
    support=high>0
    summary=dict(seed=seed,bank=record['bank'],material=record['material'],ledger=sha(path),
                 initial=record['initial'],max_score_change=record['max_score_change'],
                 support_changes=record['support_changes'],draw=info,
                 high_under_p=float(p[support].sum()),high_under_q=float(q[support].sum()),
                 high_draws=int(held[support].sum()),weighted_high=float((w*held)[support].sum()),
                 weight_sum=reset_mass,weight_sq=reset_squares,slot_totals=slot_summary)
    if joint_folder:
        summary['proposal']=meta
    return summary,task.numpy(),raw.numpy(),groups.sum(0),w.float().double().numpy()


def diversity(raw,base,mask):
    f=raw[mask,2]
    ref=base[mask,2]
    idx=np.argsort(-ref,kind='stable')
    assert f.sum()>0
    return dict(failed=int(f.sum()),failed_slots=int((f>0).sum()),
                failed_slots_both=int(((f>0)&(ref>0)).sum()),new_failed_slots=int(((f>0)&(ref==0)).sum()),
                repeated_slots=int((f>1).sum()),cap_at_five=int(np.minimum(f,5).sum()),
                effective_failed_slots=float(f.sum())**2/float(f@f),
                largest=int(f.max()),top_five=int(np.sort(f)[-5:].sum()),
                excluding_control_top_five=int(f[idx[5:]].sum()),
                contact_first=int(raw[mask,5].sum()),contact_in_five=int(raw[mask,6].sum()),
                failed_in_five=int(raw[mask,7].sum()),safety=int(raw[mask,3].sum()))


def exposure(root,mode,row,ticks,seeds=(66,67),*,joint_folder=None,plan_updates=None):
    ranks=[]
    for seed in seeds:
        ranks.append(rank(root,mode,seed,ticks,joint_folder=joint_folder,plan_updates=plan_updates))
    meta,task,counts,subtotals,w=zip(*ranks,strict=True)
    assert len({r['bank'] for r in meta})==2
    tags=np.concatenate(task)
    a=np.concatenate(counts)
    weights=np.concatenate(w)
    if row is not None:
        assert np.array_equal(np.sum(subtotals,axis=0),
                              [[v['steps'],v['done'],v['failed']] for v in row['tasks']])
        if mode!='tree':
            for i,key in ((0,'weighted_steps'),(2,'weighted_failed')):
                actual=np.bincount(tags,weights=weights*a[:,i],minlength=5)
                np.testing.assert_allclose(actual,[v[key] for v in row['tasks']],rtol=1e-10)
    base=np.concatenate([load(root/f'control-{seed}.pt')['slots']['counts'].sum(0).numpy() for seed in seeds])
    s=sum(v['weight_sum'] for v in meta)
    d=sum(v['draw']['total'] for v in meta)
    v=sum(r['weight_sq'] for r in meta)
    profile=dict(total=d,mean_weight=s/d,relative_reset_ess=s*s/(d*v),
                 high_fraction=sum(r['high_draws'] for r in meta)/d,
                 weighted_high_fraction=sum(r['weighted_high'] for r in meta)/s,
                 slots_total=len(tags),distinct=sum(sum(r['draw']['unique']) for r in meta))
    output=dict(ranks=list(meta),draw=profile,all=diversity(a,base,tags>=0),
                nongear=diversity(a,base,tags!=0),by_task=[diversity(a,base,tags==i) for i in range(5)])
    if mode!='tree':
        output['failure_weights']=dict(any=from_counts(a[:,2],weights),safety=from_counts(a[:,3],weights),
                                       timeout=from_counts(a[:,2]-a[:,3],weights))
    return output


def run(bank,root,modes=MODES):
    assert modes and modes[0]=='control' and set(modes)<=set(MODES+('loss',)) and len(modes)==len(set(modes))
    start=Path(Path('stable.path').read_text().strip())
    prior=json.loads(Path(__file__).with_name('balanced20.json').read_text())
    models=[start]
    keys=['valid-53000']
    names=['start']
    ledgers={}
    arms={}
    forests={}
    expected_sha=sha(bank.parent/'rollouts/StableScale20.pt')
    assert expected_sha=='230fee1ad8efe25aafde77d7bcb50c07a7315bf86fe306480ab128cb5082b2f6'
    test_data=load(bank/'bank.pt')
    rank_banks=[load(root/f'catalog-{s}.pt') for s in (66,67)]
    for b in rank_banks:
        check_disjoint(b,test_data)
    check_disjoint(*rank_banks)
    for arm in modes:
        mode='tree' if arm=='loss' else arm
        stem='Target'+arm.title()+'StableA'
        folder=root.with_name('runB') if arm=='loss' else root
        if arm=='loss':
            assert root.name=='runA' and 'tree' in arms
            for seed in (66,67):
                for kind in ('control','catalog'):
                    assert sha(root/f'{kind}-{seed}.pt')==sha(folder/f'{kind}-{seed}.pt')
        log=Path(stem+'.log')
        model,row=training(log,start,2,mode,details=True)
        lines=log.read_text().splitlines()
        assert len([s for s in lines if s.startswith('FIVE_OFFICIAL ')])==2
        assert sum(s.endswith(('CAP 0','CAP 0.0')) for s in lines)==2
        assert len([s for s in lines if s.startswith('TARGET_START ')])==2
        assert len([s for s in lines if s.startswith('TARGET_END ')])==2
        assert not any(s.startswith('TASK_SHARE ') for s in lines)
        assert row['initial_lr']==prior['training']['control']['initial_lr']
        assert {v['sha'] for v in row['probes'].values()}=={expected_sha}
        row['draw_summary']=summarize(log,row,mode)
        ledger=exposure(folder,mode,row,32000)
        for r in ledger['ranks']:
            init=f"TARGET_START {mode} {r['seed']} {r['bank']} {r['initial']} "
            assert any(s.startswith(init) and s.endswith(' age_zero') for s in lines)
            end=f"TARGET_END {mode} {r['seed']} 32000 {r['draw']['total']} "
            assert any(s.startswith(end) for s in lines)
        assert ledger['draw']['total']==row['all']['done']+8192
        assert ledger['all']['failed']==row['all']['failed']
        assert ledger['nongear']['failed']==row['nongear']['failed']
        if mode=='tree':
            cause_sha=sha(bank.parent/'rollouts/StableCause20.pt')
            assert sorted(s for s in lines if s.startswith('CAUSE_START '))==[
                f'CAUSE_START {seed} {cause_sha} safety' for seed in (66,67)]
            row['branch_classifier']=dict(sha=cause_sha,score='safety')
            forest=check_tree(log,folder/'tree-1000')
            forests[arm]=forest
            c=forest['counts']
            ledger['failure_weights']=c['failure_weights']
            assert c['copies']==row['splits'] and c['distinct_failed_slots']==ledger['all']['failed_slots']
            assert c['first_contact_failures']==ledger['all']['contact_first'] and c['repeat_events']>0
            assert all(forest['weights']['all'][k]==row['all'][k] for k in ('steps','done','failed'))
        else:
            assert not any(s.startswith(('CAUSE_START ','SPLIT_FINAL ','TREE_BUCKETS ','SPLIT_BUCKETS ')) for s in lines)
        mass=ledger['failure_weights']
        assert mass['any']['events']==row['all']['failed']
        assert mass['safety']['events']==ledger['all']['safety']
        assert mass['any']['slots']==ledger['all']['failed_slots']
        np.testing.assert_allclose(mass['any']['mass'],sum(r['weighted_failed'] for r in row['tasks']),rtol=1e-10)
        if mode!='control':
            reduction='loss' if arm=='loss' else 'draw'
            assert sorted(s for s in lines if s.startswith('PPO_REDUCTION '))==[
                f'PPO_REDUCTION {seed} {reduction} rollout' for seed in (66,67)]
            assert len([s for s in lines if s.startswith('PPO_COVERAGE ')])==2
            ledger['coverage']=audit_coverage(folder,mode,(66,67),32000,arm=='loss',ledger,row,control=root)
            row['reduction']=reduction
        else:
            assert not any(s.startswith('PPO_REDUCTION ') for s in lines)
        ledgers[arm]=ledger
        arms[arm]=row
        keys.append(stem+'-54000')
        names.append(arm)
        models.append(model)
    digest,stats,results,slots=audit(bank,models,keys)
    assert digest==prior['bank'] and stats[keys[0]]==prior['stats'][keys[0]]
    pairs={name+'_minus_'+names[j]:compare(results[j],results[i],slots)
           for i,name in enumerate(names) for j in range(i)}
    changes={m:account(arms['control'],arms[m]) for m in modes[1:]}
    return dict(bank=digest,stats=stats,pairs=pairs,training=arms,accounting=changes,exposure=ledgers,
                tree_audit=forests.get('tree'),loss_audit=forests.get('loss'),
                validation_causes=validation(bank,keys,names,results,slots,pairs))


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2]),tuple(sys.argv[3:]) or MODES),
                     indent=2,allow_nan=False))
