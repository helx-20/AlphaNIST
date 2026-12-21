"""Audit the frozen, unperturbed source stream and its matched fork experiments."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch
from fork_panel import validate, FLAGS, LEADS, outcomes


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(folder):
    path = folder/'panel.pt'
    panel = torch.load(path, map_location='cpu', weights_only=True)
    checksum = sha(path)
    rows, x = panel['rows'], panel['states']
    cfg = panel['cfg']
    validate(rows,x)
    assert cfg['flags']==list(FLAGS) and cfg['fresh']==30 and cfg['copies']==32
    assert cfg['sha']=='95cc37b7206a80ddf1cd6890c95b71652fabf048fad1bb41a540fafec4fad0fd'
    n = cfg['n']
    assert panel['counts'][:,0].sum()==cfg['ticks']*n
    assert torch.equal(torch.bincount(rows['cell']%5,minlength=5),panel['counts'][:,2])
    assert torch.equal(panel['bank']['cells'][x['slot']],x['cell'])
    assert (rows['tick'] > cfg['warmup']).all() and (rows['tick'] <= cfg['warmup']+cfg['ticks']).all()
    order = x['age'].argsort(descending=True,stable=True)
    parts = list(order.split(n//32))
    extra = {}
    same_exact=None
    if cfg.get('source_sampler')=='uniform_within_task':
        c=panel['draw_counts']
        tasks=panel['bank']['cells']%5
        assert c.shape==tasks.shape and (c>=torch.bincount(rows['slot'].long(),minlength=len(c))).all()
        assert c.sum()>=n+panel['counts'][:,1].sum()
        extra['uniform_draws_including_warmup']=dict(total=int(c.sum()),
            by_task=[int(c[tasks==t].sum()) for t in range(5)],distinct_slots=int((c>0).sum()),
            max_per_slot=int(c.max()),focus={i:int(c[i]) for i in cfg['sensitivity_slots']})
    h = hashlib.sha256()
    if (folder/'rolling.pt').exists():
        assert not any(folder.glob('fork-*.pt'))
        b = torch.load(folder/'rolling.pt',map_location='cpu',weights_only=True)
        a = torch.load(folder/'original.pt',map_location='cpu',weights_only=True)
        assert b['panel']==a['panel']==checksum and b['seed']==cfg['seed']+90000
        for dest in (folder/'original.pt',folder/'rolling.pt'):
            h.update(bytes.fromhex(sha(dest)))
        def field(k):
            return b[k]
        assert b['start'].shape == b['lanes'].shape == b['length'].shape == (len(order),32)
        assert b['flags'].shape==(len(order),32,6) and b['flags'].any(2).all()
        assert (b['spread']>0).all() and b['initial_error'].max()<=1e-4
        assert b['lanes'].min()>=0 and b['lanes'].max()<n
        assert (b['length']>0).all() and (x['age'][:,None]+b['length']<=cfg['horizon']).all()
        assert (b['start']%b['interval']==0).all() and (b['start']>=0).all()
        assert (b['start']==b['start'][:,:1]).all() and (b['start']+b['length']<=b['ticks']).all()
        idx=(b['lanes']*(b['ticks']+1)+b['start']).flatten().argsort()
        lane,start,length=[b[k].flatten()[idx] for k in ('lanes','start','length')]
        assert ((lane[1:]!=lane[:-1]) | (start[1:]>=start[:-1]+length[:-1])).all()
        assert torch.equal(a['indices'].sort().values,torch.where(~x['control'])[0])
        ix=a['indices']
        assert (a['length']<=x['lead'][ix]).all() and torch.equal(a['length']>0,a['flags'].any(1))
        assert (a['length']>=0).all() and a['initial_error'].max()<=1e-4
        extra['rolling_ticks']=b['ticks']
        extra['occupied_steps']=int(length.sum())
        extra['original_lane']={}
        same_exact=torch.zeros_like(x['control'])
        same_exact[ix]=(a['flags']==rows['flags'][x['id'][ix]]).all(1) & (a['length']==x['lead'][ix])
        for k in LEADS:
            use=x['lead'][ix]==k
            ref=rows['flags'][x['id'][ix]]
            flags=a['flags']
            valid=use & ~flags[:,0]
            exact=(flags==ref).all(1) & (a['length']==k)
            extra['original_lane'][k]=dict(states=int(use.sum()),valid=int(valid.sum()),
                exact_flags_and_time=int((exact & valid).sum()),
                failed_by_lead=int((outcomes(flags)[1] & (a['length']>0) & valid).sum()),
                still_active=int((valid & (a['length']==0)).sum()),
                earlier_end=int((valid & (a['length']>0) & (a['length']<k)).sum()),
                safety_states=int((valid & ref[:,1:4].any(1)).sum()),
                exact_safety=int((valid & ref[:,1:4].any(1) & exact).sum()),
                immediate_max_abs_error=float(a['initial_error'][use].max()) if use.any() else None)
        count=None
    else:
        all_batches = sorted(folder.glob('fork-*.pt'))
        assert len(all_batches) == len(parts)
        batches = []
        for i,(dest,ix) in enumerate(zip(all_batches,parts,strict=True)):
            assert dest.name == f'fork-{i:03d}.pt'
            b = torch.load(dest,weights_only=True,map_location='cpu')
            assert b['panel']==checksum and torch.equal(b['indices'],ix)
            assert b['seed']==cfg['seed'] + 90000 + i
            assert b['lanes'].shape==(len(ix),32) and b['lanes'].unique().numel()==len(ix)*32
            assert b['lanes'].min()>=0 and b['lanes'].max()<n
            assert b['flags'].shape==(len(ix),32,6) and b['flags'].any(2).all()
            assert (b['length']>0).all() and (x['age'][ix,None]+b['length']<=cfg['horizon']).all()
            assert b['initial_error'].max()<=1e-4 and (b['spread']>0).all()
            h.update(bytes.fromhex(sha(dest)))
            batches.append(b)
        restored = order.argsort()
        def field(k):
            return torch.cat([b[k] for b in batches])[restored]
        assert torch.equal(field('indices'),torch.arange(len(order)))
        count=len(parts)
    flags, length, e = field('flags'),field('length'),field('path_error')
    live = (torch.arange(20)[None,None] < torch.minimum(length[:,30:],x['lead'][:,None])[:,:,None])
    live &= ~x['control'][:,None,None]
    assert torch.equal(e>=0,live)
    assert torch.isfinite(e).all()
    fault,fail = outcomes(flags)
    base = dict(config=cfg,panel_sha=checksum,batch_digests_sha=h.hexdigest(),batches=count,**extra,
                stream_steps_valid_failed_excluded=panel['counts'].tolist(),
                immediate_max_abs_error=float(field('initial_error').max()),
                minimum_action_variance_sum=float(field('spread').min()),
                original_failures=len(rows['id']),distinct_source_slots=len(rows['slot'].unique()),
                replay_exclusions=int(fault[:,:30].sum()),tape_exclusions=int(fault[~x['control'],30:].sum()))
    y = dict(fail=fail.numpy(),fault=fault.numpy(),flags=flags.numpy(),
             length=length.numpy(),error=e.numpy())
    if same_exact is not None:
        y['same_exact']=same_exact.numpy()
    meta = {k:v.numpy() for k,v in x.items() if k in ('id','slot','lead','age','control','cell','top','score','lane')}
    return base,{k:v.numpy() for k,v in rows.items()},meta,y


def ci(a):
    return np.percentile(a,[2.5,97.5],axis=0).tolist()


def cluster_stats(slots, values, paired=False):
    """Use identical source-slot bootstrap draws for both estimands."""
    assert len(slots)==len(values)>0 and values.ndim==slots.ndim==1
    u,index = np.unique(slots,return_inverse=True)
    sums = np.bincount(index,weights=values)
    counts = np.bincount(index)
    means = sums / counts
    gen = np.random.default_rng(53000)
    record, equal = [], []
    for _ in range(50):
        pick = gen.integers(0,len(u),size=(100,len(u)))
        record.append(sums[pick].sum(1)/counts[pick].sum(1))
        equal.append(means[pick].mean(1))
    name='equal_slot_difference' if paired else 'equal_slot_mean'
    return {name:float(means.mean()),'equal_slot_interval':ci(np.concatenate(equal)),
            'record_interval':ci(np.concatenate(record)), 'distinct_slots':len(u),
            'largest_slot_records':int(counts.max()),'single_record_slots':int((counts==1).sum())}


def dist(x):
    return np.percentile(x,[0,10,50,90,100]).tolist() if len(x) else None


def quality(data):
    base, rows, x, y = data
    tasks = base['config']['tasks']
    src, lead, rid = ~x['control'], x['lead'], x['id']
    slot = rows['slot'][rid]
    valid = ~y['fault'][:,:30]
    failed = y['fail'][:,:30]
    early = failed & (y['length'][:,:30]<=lead[:,None])
    assert (valid.sum(1)>0).all() and not (failed & ~valid).any()
    per = failed.sum(1) / valid.sum(1)
    prompt = early.sum(1) / valid.sum(1)
    hazard = rows['flags'][:,1:4].any(1)
    assert (hazard | rows['flags'][:,5]).all()

    def summary(use, interval=False):
        if not len(per[use]):
            return None
        v,f = valid[use],failed[use]
        lengths = y['length'][use,:30]
        p = per[use]
        total = int((lengths*v).sum())
        short = prompt[use]
        within = early[use]
        assert (short<=p).all()
        out = dict(states=len(p),valid=int(v.sum()),failed=int(f.sum()),steps=total,
                   failed_by_lead=int(within.sum()),mean=float(p.mean()),
                   by_lead=dict(mean=float(short.mean()),at_least_90pct=int((short>=.9).sum()),
                                all_30=int((within.sum(1)==30).sum()),zero=int((short==0).sum()),
                                safety_attempts=int((y['flags'][use,:30,1:4].any(2)&within).sum())),
                   valid_remaining_mean=total/int(v.sum()),
                   safety=int((y['flags'][use,:30,1:4].any(2)&v).sum()),
                   raw10k=10000*int(f.sum())/total,
                   at_least_90pct=int((p>=.9).sum()),all_30=int((f.sum(1)==30).sum()),
                   zero=int((p==0).sum()),median=float(np.median(p)))
        if interval:
            out.update(cluster_stats(slot[use],p))
            out['by_lead'].update(cluster_stats(slot[use],short))
        return out

    def paired(k,which=None):
        eligible=np.ones_like(src) if which is None else which[rid]
        i = np.where(src & (lead == k) & eligible)[0]
        j = np.where(~src & (lead == k) & eligible)[0]
        if not len(j):
            return None
        by_id = dict(zip(rid[i],i))
        m = np.array([by_id[r] for r in rid[j]])
        assert np.array_equal(x['age'][m],x['age'][j])
        delta = per[m]-per[j]
        quick = prompt[m]-prompt[j]
        unique = len(set(zip(rows['tick'][rid[j]],x['lane'][j])))
        return dict(source=summary(m),other=summary(j),difference=float(delta.mean()),
                    **cluster_stats(slot[m],delta,paired=True),
                    by_lead=dict(difference=float(quick.mean()),**cluster_stats(slot[m],quick,paired=True)),
                    distinct_control_states=unique,
                    same_slot=int((x['slot'][m]==x['slot'][j]).sum()))

    def parity(use,k):
        valid = ~y['fault'][use,30:]
        t = y['length'][use,30:]
        orig = rows['flags'][rid[use],None,:]
        outcome = y['flags'][use,30:]
        same = (outcome==orig).all(2)
        forced = y['fail'][use,30:]
        err = y['error'][use]
        path = []
        for j in range(k):
            v = err[:,:,j]
            path.append(dist(v[(v>=0)&valid]))
        return dict(attempts=int(valid.sum()),failed_by_lead=int((forced & valid & (t<=k)).sum()),
                    failed_at_lead=int((forced & valid & (t==k)).sum()),
                    exact_flags_and_time=int((same & valid & (t==k)).sum()),
                    earlier_end=int(((t<k)&valid).sum()),still_active=int(((t>k)&valid).sum()),
                    preaction_max_abs_state_error_min_p10_p50_p90_max=path)

    # The two highest-frequency gear slots in the adaptive reference panel.
    # Use these exact slot IDs in both production streams on that catalog.
    focus = base['config'].get('sensitivity_slots')
    if focus is None:
        gear = rows['slot'][rows['cell']%5==0]
        ids,counts=np.unique(gear,return_counts=True)
        focus=ids[np.argsort(-counts,kind='stable')[:2]].tolist()
    base['sensitivity_slots']={}
    for idx in focus:
        sel=rows['slot']==idx
        base['sensitivity_slots'][idx]=dict(failures=int(sel.sum()),first_step=int((sel & (rows['length']==1)).sum()),
            median_length=float(np.median(rows['length'][sel])) if sel.any() else None,
            terminal_flag_counts=dict(zip(FLAGS,map(int,rows['flags'][sel].sum(0)))))
    exclusions = [(str(idx),rows['slot']!=idx) for idx in focus]
    if len(focus)>1:
        exclusions.append(('both',~np.isin(rows['slot'],focus)))
    def fidelity(use):
        # Post hoc. Passing the playback check itself selects for predictable outcomes.
        destination=(y['flags'][:,30:]==rows['flags'][rid,None,:]).all(2)
        passed=destination & (y['length'][:,30:]==lead[:,None])
        valid=use & ~y['fault'][:,30:].any(1)
        masks={'two_destination_matches':valid & passed.all(1),
               'fewer_than_two_matches':valid & ~passed.all(1)}
        if 'same_exact' in y:
            masks['all_three_matches']=masks['two_destination_matches'] & y['same_exact']
        return {key:dict(all=summary(mask),safety=summary(mask & hazard[rid])) for key,mask in masks.items()}

    by_lead = {}
    for k in LEADS:
        use = src & (lead==k)
        if not use.any():
            continue
        assert not (use & x['top'] & (x['age']==0)).any()
        by_lead[k]=dict(
            all=summary(use,True),active=summary(use & (x['age']>0)),
            excluding={key:dict(all=summary(use & sel[rid]),safety=summary(use & sel[rid] & hazard[rid]))
                       for key,sel in exclusions},
            common=summary(use & (rows['length'][rid]>=20),True),
            safety=summary(use & hazard[rid],True),
            common_safety=summary(use & hazard[rid] & (rows['length'][rid]>=20),True),
            timeout=summary(use & ~hazard[rid],True),
            safety_active=summary(use & hazard[rid] & (x['age']>0),True),
            repeatable_active=dict(
                active_sources=int((use & (x['age']>0)).sum()),
                active_high_risk=int((use & x['top']).sum()),
                at_least_90pct_by_lead=int((use & (x['age']>0) & (prompt>=.9)).sum()),
                high_risk_at_least_90pct_by_lead=int((use & x['top'] & (prompt>=.9)).sum()),
                safety_at_least_90pct_by_lead=int((use & (x['age']>0) & hazard[rid] & (prompt>=.9)).sum()),
                high_risk_safety_at_least_90pct_by_lead=int((use & x['top'] & hazard[rid] & (prompt>=.9)).sum())),
            by_cause_safety={name:summary(use & rows['flags'][rid,t]) for t,name in
                             [(1,'abnormal'),(2,'contact'),(3,'oob')]},
            safety_top=summary(use & hazard[rid] & x['top']),
            safety_below=summary(use & hazard[rid] & ~x['top'] & (x['age']>0)),
            top_decile=summary(use & x['top']),remaining=summary(use & ~x['top'] & (x['age']>0)),
            by_task={name:summary(use & (x['cell']%5==t)) for t,name in enumerate(tasks)},
            by_age={str(lo)+'-'+str(hi-1):summary(use & (x['age']>=lo) & (x['age']<hi))
                    for lo,hi in ((0,1),(1,32),(32,100),(100,300),(300,375))},
            matched=paired(k),matched_safety=paired(k,hazard),matched_timeout=paired(k,~hazard),
            replayed_actions=parity(use,k),replayed_safety=parity(use & hazard[rid],k),
            playback_sensitivity=fidelity(use),
            age_min_p10_p50_p90_max=dist(x['age'][use]),
            risk_min_p10_p50_p90_max=dist(x['score'][use]))
    base['leads']=by_lead

    def coverage(selected):
        out=dict(failures=int(selected.sum()),length_min_p10_p50_p90_max=dist(rows['length'][selected]))
        for k in LEADS:
            out[k]={}
            for p in (32,8,1):
                eligible=rows[f'eligible_{p}_{k}'][selected]
                hit=rows[f'hit_{p}_{k}'][selected]
                assert (eligible | ~hit).all()
                out[k][p]=dict(eligible=int(eligible.sum()),hit=int(hit.sum()))
        return out
    base['terminal_flag_counts'] = dict(zip(FLAGS, map(int,rows['flags'].sum(0))))
    base['coverage'] = {key:coverage(sel) for key,sel in [
        ('all',np.ones_like(hazard)),('safety',hazard),('timeout',~hazard),
        *[('excluding_'+key,sel) for key,sel in exclusions],
        *[(t,rows['cell']%5==j) for j,t in enumerate(tasks)]]}
    common=[]
    for k in LEADS:
        i=np.where(src & (lead == k) & (rows['length'][rid]>=20))[0]
        common.append(i[np.argsort(rid[i])])
    a,b,c = common
    assert np.array_equal(rid[a],rid[b]) and np.array_equal(rid[a],rid[c])
    if len(a):
        base['common_5_minus_20'] = dict(states=len(a),difference=float(np.mean(per[a]-per[c])),
                                           **cluster_stats(slot[a],per[a]-per[c],paired=True))
    use=hazard[rid[a]]
    if use.any():
        diff=per[a[use]]-per[c[use]]
        base['common_safety_5_minus_20']=dict(states=len(diff),difference=float(diff.mean()),
                                             **cluster_stats(slot[a[use]],diff,paired=True))
    return base


if __name__=='__main__':
    torch.set_num_threads(2)
    print(json.dumps(quality(read(Path(sys.argv[1]))),allow_nan=False,indent=2))
