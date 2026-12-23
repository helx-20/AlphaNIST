"""Measure the change in the simulated effect of removing one action bound."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from five import TASKS
from wrist_replay import MODELS,CASES
from joint_tape import read_case,tape,prefix,merge
from search_scoring import contrasts


CUTS=(100,200,350,375)


def events(r):
    end=r['length']
    ok=r['category']==0
    return {**{'by'+str(k):ok&(end<=k) for k in CUTS},'safety':r['category']==1,'timeout':r['category']==2}


def report(r):
    n=len(r['length'])
    assert n%5==0 and r['first'].shape==(n,)
    e=events(r)
    assert np.all(e['by375'].astype(int)+e['safety']+e['timeout']==1)
    def count(mask):
        return dict(n=int(mask.sum()),clipped=int(((r['first']>0)&mask).sum()),
                    **{k:int((a&mask).sum()) for k,a in e.items()})
    return dict(all=count(np.ones(n,dtype=bool)),
                tasks={t:count(r['task']==i) for i,t in enumerate(TASKS)})


def concordance(a,b):
    """All-path transitions and agreement on lanes without an intervention."""
    n=len(a['length'])
    same=(a['category']==b['category'])
    equal=(a['flags']==b['flags']).all(1)
    changed=(a['category']==0)!=(b['category']==0)
    def row(mask):
        transition=np.bincount(3*a['category'][mask]+b['category'][mask],minlength=9).reshape(3,3)
        return dict(n=int(mask.sum()),transition=transition.tolist(),category_flips=int((mask&~same).sum()),
                    success_flips=int((mask&changed).sum()),different_flags=int((mask&~equal).sum()),
                    different_length=int((mask&(a['length']!=b['length'])).sum()))
    none=a['first']==0
    both=b['first']==0
    return dict(all=row(np.ones(n,dtype=bool)),reference_never=row(none),both_never=row(none&both),
                reference_only=row(~none&both),other_only=row(none&~both),
                same_first=int(((a['first']==b['first'])&~none).sum()))


def timed_out(early,late,alternate):
    """Describe the originally timed-out lanes. Never use this subset as the main endpoint."""
    timeout=late['category']==2
    success=early['category']==0
    def describe(mask):
        selected=mask&timeout
        return dict(n=int(selected.sum()),crossed=int(((late['first']>0)&selected).sum()),
                    outcomes=np.bincount(alternate['category'][selected],minlength=3).tolist())
    out={'all':describe(np.ones_like(timeout)),'unsafe55':describe(early['category']==1),
         'timeout55':describe(early['category']==2)}
    for l,h in zip((0,*CUTS[:-1]),CUTS,strict=True):
        out[f'success55_{l+1}_{h}']=describe(success&(early['length']>l)&(early['length']<=h))
    assert sum(z['n'] for k,z in out.items() if k!='all')==out['all']['n']
    return out


def effects(rows,slots,reps=5000):
    """Paired difference in differences; input is already ordered by task."""
    assert set(rows)==set(MODELS) and slots.shape[0]==5
    masks={m:{case:events(x) for case,x in cases.items()} for m,cases in rows.items()}
    columns={}
    for arm in ('plain','fixed'):
        for key in ('by100','by200','by350','by375','safety','timeout'):
            def point(age,case):
                return masks[arm+str(age)][case][key].astype(np.int8)
            for case in ('release','repeat'):
                diff={}
                for age in (55,59):
                    diff[age]=point(age,case)-point(age,'full')
                    columns[f'{arm}{age}_{case}_{key}']=diff[age]
                columns[f'{arm}_change_{case}_{key}']=diff[59]-diff[55]
            # Recompute the intervention against each full-cap replay separately.
            # Direct paired draws retain their covariance; do not subtract two CIs.
            for age in (55,59):
                relative=point(age,'release')-point(age,'repeat')
                assert np.array_equal(relative,columns[f'{arm}{age}_release_{key}']-
                                     columns[f'{arm}{age}_repeat_{key}'])
                columns[f'{arm}{age}_vs_repeat_{key}']=relative
            change=columns[f'{arm}59_vs_repeat_{key}']-columns[f'{arm}55_vs_repeat_{key}']
            assert np.array_equal(change,columns[f'{arm}_change_release_{key}']-
                                  columns[f'{arm}_change_repeat_{key}'])
            columns[f'{arm}_change_vs_repeat_{key}']=change
            if key in ('by100','by375','timeout'):
                # Compare late-versus-early drift under each cap rule separately.
                for case in ('full','release'):
                    columns[f'{arm}_drift_{case}_{key}']=point(59,case)-point(55,case)
    # Contrasts of paired differences can range from -2 to +2 per trial.
    z=np.stack(list(columns.values()),axis=-1).reshape(1,5,slots.shape[1],-1)
    out=contrasts(z/2,slots[None],list(columns),reps=reps)
    for k,stats in out.items():
        for record in stats.values():
            record['pp']*=2.
            record['interval']=[2.*v for v in record['interval']]
        net=int(columns[k].sum())
        assert abs(stats['macro']['pp']-100.*net/slots.size)<1.e-9
        stats['net']=net
    return out


def assemble(batches):
    def order(v):
        assert v.shape[:2]==(8,2560)
        return v.reshape(8,5,512,*v.shape[2:]).swapaxes(0,1).reshape(20480,*v.shape[2:])
    data={k:order(np.stack([v[k] for v in batches])) for k in ('category','flags','length','first')}
    data['task']=np.repeat(np.arange(5),4096)
    return data


def run(root):
    cases={k:{} for k in MODELS}
    proof={m:{} for m in MODELS}
    v={m:{case:[] for case in CASES} for m in MODELS}
    refs={k:{case:[] for case in CASES[1:]} for k in MODELS}
    for m in MODELS:
        for case in CASES:
            proof[m][case],cases[m][case]=read_case(root,m,case)
    panel=cases[MODELS[0]]['full']
    repeated={m:[] for m in MODELS}
    maximum=0.
    for j,base in enumerate(panel):
        common=None
        for m in MODELS:
            for case in CASES:
                item=cases[m][case][j]
                for field in ('seed','lane','initial','slots','task','names','tag','start_xy_z_tilt'):
                    assert item[field]==base[field]
                d=tape(root,m,case,item)
                if common is None:
                    common=d['noise']
                torch.testing.assert_close(common,d['noise'],atol=2.e-5,rtol=1.e-5)
                maximum=max(maximum,float((common-d['noise']).abs().max()))
                if case=='full':
                    a=d
                else:
                    refs[m][case].append(prefix(a,d,case))
                    if case=='repeat':
                        repeated[m].append(prefix(a,d,case,full_repeat=True))
                v[m][case].append({k:d[k].numpy() for k in ('category','flags','length','first')})
    slots=np.stack([q['slots'] for q in panel]).reshape(8,5,512).swapaxes(0,1).reshape(5,4096)
    data={m:{case:assemble(batch) for case,batch in group.items()} for m,group in v.items()}
    counts={m:{case:report(r) for case,r in group.items()} for m,group in data.items()}
    comparison={m:{case:dict(prefix=merge(refs[m][case]),alignment=concordance(group['full'],group[case]))
                   for case in CASES[1:]} for m,group in data.items()}
    delay={arm:{case:timed_out(data[arm+'55']['full'],data[arm+'59']['full'],data[arm+'59'][case])
                for case in CASES[1:]} for arm in ('plain','fixed')}
    return dict(proof=proof,counts=counts,prefix_check=comparison,noise=maximum,slots=len(np.unique(slots)),
                full_repeat={m:merge(v) for m,v in repeated.items()},timeout59=delay,effects=effects(data,slots))


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
