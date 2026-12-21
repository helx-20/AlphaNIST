"""Check the fixed-start denominator and all terminal weights after complete follow-up."""
import json
from pathlib import Path
import sys
import math
import torch
import numpy as np
from matched import sha
from failure_mass import from_cohort
from target_reset import probabilities
from target_calibration import MODES,selection


def check(a,*,by_cause=False):
    cfg=a['cfg']
    tag=a['mode']
    k=cfg['per_task']
    tape=a['issued']
    selected=a['wanted']
    cells=a['cells']
    joint=tag=='combo'
    p,q=probabilities(cells,a['high'] if tag in ('guided','combo') else None,mix=1/9 if joint or a.get('diagnostic') else .5)
    torch.testing.assert_close(a['p'],p,rtol=1e-11,atol=1e-13)
    torch.testing.assert_close(a['q'],q,rtol=1e-11,atol=1e-13)
    task=cells[tape]%5
    assert torch.equal(selected,selection(task,k)) and len(tape)==len(selected)
    assert cfg['horizon']==375 and cfg['factor']==.9
    cohort=selected.numpy()
    count=len(tape)
    assert a['total']>count and a['ticks']>cfg['horizon']
    obs=a['observations'].numpy()
    assert np.isfinite(obs).all() and len(obs)+cfg['n']==a['total']
    assert ((obs[:,0]>=0)&(obs[:,0]<a['total'])).all()
    used=obs[obs[:,0]<count]
    root,slot,age=used[:,:3].astype(np.int64).T
    assert np.array_equal(used[:,:3],np.stack((root,slot,age),1))
    weight,failure,safety=used[:,3:].T
    assert np.isin(failure,[0,1]).all() and np.isin(safety,[0,1]).all()
    assert (safety<=failure).all() and ((1<=age)&(age<=cfg['horizon'])).all()
    assert np.array_equal(slot,tape.numpy()[root])
    ratio=(p[tape]/q[tape]).float().double().numpy()
    expected=ratio.copy()
    pairs=a['pairs'].numpy()
    assert pairs.shape==(a['copies'],2)
    assert (pairs>=0).all() and (pairs<a['total']).all()
    if tag in ('tree','combo'):
        assert a['copies']>a['events']>a['repeats']>0
        assert len(np.unique(pairs))==pairs.size
        drop,keep=pairs.T
        both=(drop<count)&(keep<count)
        assert torch.equal(task[drop[both]],task[keep[both]])
        expected[drop[drop<count]]=0.
        expected[keep[keep<count]]*=2.
        assert np.array_equal(ratio[drop[both]],ratio[keep[both]])
        assert np.isin(weight/ratio[root],[1/16,1/8,1/4,1/2,1,2]).all()
    else:
        assert not len(pairs) and a['repeats']==a['copies']==a['events']==0
        assert np.array_equal(weight,ratio[root])
    def roots(value):
        return np.bincount(root,weights=value,minlength=count)
    mass=roots(weight)
    assert np.array_equal(mass,expected)
    leaves=roots(np.ones_like(weight))
    assert (leaves<=16).all() and (leaves[expected==2*ratio]==1).all()
    score=(a['high'].numpy()>0).astype(float)
    first=tape.numpy()
    gain=roots(weight*failure)
    raw=roots(failure)
    loss=roots(weight*safety)
    def member(mask):
        z=cohort&mask
        m=z[root]
        n=int(z.sum())
        assert n and m.any()
        f=gain[z]
        assert (f<=mass[z]).all()
        h=score[first[z]]>0
        rates=dict(starts=int(h.sum()),failed_roots=int((f[h]>0).sum()),
                   safety_roots=int((loss[z][h]>0).sum()),mass=float(f[h].sum()),
                   safety_mass=float(loss[z][h].sum()),
                   failure_share=float(f[h].sum()/f.sum()) if f.sum()>0 else None,
                   safety_share=float(loss[z][h].sum()/loss[z].sum()) if loss[z].sum()>0 else None)
        losses={name:from_cohort(weight[m]*terminal[m],total[z],first[z])
                for name,terminal,total in [('any',failure,gain),('safety',safety,loss),
                                             ('timeout',failure-safety,gain-loss)]}
        # For a fixed number of accepted starts, a killed root contributes zero.
        return dict(starts=n,failure_weights=losses,high_group=rates,dropped=int((mass[z]==0).sum()),weight_two=int((mass[z]==2).sum()),
                    roulette_survivors=int((mass[z]==2*ratio[z]).sum()) if tag in ('tree','combo') else 0,
                    leaves=int(m.sum()),branched=int((leaves[z]>1).sum()),
                    failed_leaves=int(raw[z].sum()),failed_roots=int((raw[z]>0).sum()),
                    raw_leaf_fraction=float(raw[z].sum()/m.sum()),weighted_failures=float(f.sum()),
                    estimated_failure=float(f.sum()/n),normalized_failure=float(f.sum()/mass[z].sum()),
                    weighted_safety_per_start=float(loss[z].sum()/n),
                    mean_terminal_mass=float(mass[z].mean()),mean_start_mass=float(ratio[z].mean()),
                    mean_weighted_length=float((weight[m]*age[m]).sum()/n),
                    high_start_share=float(score[first[z]].mean()),
                    high_weighted_start=float((ratio[z]*score[first[z]]).mean()),
                    high_terminal_per_start=float((mass[z]*score[first[z]]).mean()),
                    relative_start_ess=float(ratio[z].sum()**2/(n*(ratio[z]**2).sum())),
                    terminal_ess=float(weight[m].sum()**2/(weight[m]**2).sum()))
    summary=member(task.numpy()>=0)
    assert summary['starts']==5*k
    data=dict(overall=summary,by_task=[member(task.numpy()==j) for j in range(5)],
              ticks=a['ticks'],steps=a['ticks']*cfg['n'],all_generated_starts=a['total'],
              clipped_steps=a['cap_count'],events=a['events'],copies=a['copies'],repeats=a['repeats'],
              cohort_stops_at_ticket=count-1,initial_digest=a['signature'],
              expected_high_share=float(p.numpy()@score))
    # Rows are tasks and columns follow the within-task draw order. The simulation can induce dependence through the shared split pool.
    aligned=np.stack([np.where(cohort&(task.numpy()==j))[0] for j in range(5)])
    ordinary=data,gain[aligned],mass[aligned],aligned
    return (*ordinary,loss[aligned]) if by_cause else ordinary


def compare(a,b,pairs,aligned):
    delta=b-a
    k=a.shape[1]
    se=[]
    for j in range(5):
        ids=aligned[j]
        z=delta[j]-delta[j].mean()
        var=z@z
        # Accumulate the two contributions of a roulette pair together.
        if len(pairs):
            idx=np.full(max(ids.max(),pairs.max())+1,-1,dtype=int)
            idx[ids]=np.arange(k)
            v=idx[pairs]
            v=v[(v>=0).all(1)]
            var+=2*float(z[v[:,0]]@z[v[:,1]])
        se.append(math.sqrt(max(0,var)/(k*(k-1))))
    mean=100*float(delta.mean())
    sd=100*float(np.linalg.norm(se))/5
    return dict(failure_difference_pp=mean,per_task_pp=(delta.mean(1)*100).tolist(),
                ticket_pair_se_pp=sd,approximate_range_pp=[mean-1.96*sd,mean+1.96*sd])


def repeat_check(previous,a,reference):
    assert a['mode']==previous['mode'] and a['mode'] in ('control','guided')
    old=previous['cfg']
    seed=old['seed']+100000
    assert a['cfg']==dict(old,run_seed=seed,reference_cohort=reference,
                          draw_seed=seed+27000,coin_seed=seed+28000,actor_seed=seed+24000)
    for k in ('cells','p','q','high'):
        assert torch.equal(a[k],previous[k])
    assert not torch.equal(a['issued'][:1024],previous['issued'][:1024])


def run(folder):
    arms={}
    diff={}
    repeat=folder.name=='calibrationRepeat53'
    for tag in (('control','guided') if repeat else MODES):
        path=folder/f'{tag}.pt'
        a=torch.load(path,map_location='cpu',weights_only=True)
        assert a['mode']==tag
        if repeat:
            ref_dir=folder.with_name('calibration53')
            previous=torch.load(ref_dir/f'{tag}.pt',map_location='cpu',weights_only=True)
            repeat_check(previous,a,sha(ref_dir/'control.pt'))
        if tag=='tree':
            assert a['score_sha']==sha(folder.parent.parent/'rollouts/StableCause20.pt')
        else:
            assert a['score_sha']==(a['cfg']['classifier'] if tag=='guided' else None)
        stats,gain,mass,ids,safety=check(a,by_cause=True)
        arms[tag]=dict(stats,digest=sha(path),score_sha=a['score_sha'])
        if tag=='control':
            ref=a
            target=ids
            base=gain
            base_safety=safety
        else:
            assert a['cfg']==ref['cfg'] and torch.equal(a['cells'],ref['cells'])
            assert torch.equal(a['high'],ref['high']) and np.array_equal(ids,target)
            if tag=='tree':
                assert a['signature']==ref['signature'] and torch.equal(a['issued'],ref['issued'])
            pairs=a['pairs'].numpy()
            row=compare(base,gain,pairs,ids)
            row['safety']=compare(base_safety,safety,pairs,ids)
            row['timeout']=compare(base-base_safety,gain-safety,pairs,ids)
            assert np.isclose(row['failure_difference_pp'],row['safety']['failure_difference_pp']+
                              row['timeout']['failure_difference_pp'])
            diff[tag+'_minus_control']=row
    return dict(config=ref['cfg'],arms=arms,differences=diff)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
