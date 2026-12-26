"""Validate the 48 evaluations and re-create the 44 paired comparisons."""
from pathlib import Path
import json,sys
import numpy as np
import torch

import opposed_panel as native
import opposed_scale as extra
from opposed_stats import analyze,ORDER,AGES,NEW,REF
from slot_probe import control,read,MARKERS as EARLIER,PIN
from probe_panel import KEY as PREVIOUS,FILES
from renew_report import pair
from five_development import audit,five_log,summary
from fixed_five import TASKS,STAMP,verify
from global_suite import lanes
from long_panel import indicators
from replica_metric import check_slots
from state_risk import digest

METHODS=(NEW,)
KEYS=extra.ACTIVE
KEY={v:k for k,v in KEYS.items()}
assert len(KEY)==8 and AGES==native.AGES and REF==native.REF and NEW==native.NEW
assert set(KEY)=={(NEW,t) for t in AGES}
assert PIN=='2a2956f201afa5c169ec02490c97576364859d5db252a0332a0ef055f1942ba0'
MARKERS=('OPPOSED_SCALE ',*EARLIER)


def manifests(root,ref,files,stages=None):
    rows={}
    inputs=None
    own=extra.STAGES if stages is None else stages
    for stage in own:
        f=extra.metadata(stage)
        d=read(f,files)
        assert d==extra.make(root,stage,False)
        assert d['n']==9600 and d['stage']==stage and d['seeds']==list(extra.SEEDS)
        assert digest(Path(extra.__file__))==d['program'] and d['base']==extra.EVAL
        assert d['gate']==ref['gate']==extra.GATE
        for file,h in d['original'].items():
            assert h==ref['files'][file]
        if inputs is None:
            inputs=d['inputs']
        assert d['inputs']==inputs
        for key,y in d['models'].items():
            assert key not in rows and y['key']==key
            n=native.label(*KEYS[key])
            assert y['multiplier']==extra.MULT and y['name']==n and y['gpu']==extra.CARDS
            assert y['source']==ref['training'][n]['sha']==ref['totals'][n]['sha']
            path=extra.endpoint(root,key)
            assert y['sha']==digest(path)
            sign=f"OPPOSED_SCALE {key} evaluate.py {d['program']} {stage} {extra.MULT}"
            rows[key]=(path,y['sha'],files[f.name],sign)
    assert set(rows)=={k for s in own for k in extra.STAGES[s]}
    assert len({y[1] for y in rows.values()}|{ref['totals'][native.label(*KEYS[k])]['sha'] for k in rows})==2*len(rows)
    return rows


def confirm(lines,sign):
    assert [s for s in lines if s.startswith(MARKERS)]==[sign]


def scaled(root,rows,slots,ref):
    names=[KEY[m,t] for m in METHODS for t in AGES if KEY[m,t] in rows]
    assert len(names)==len(rows)
    actors={k:(k,rows[k][0]) for k in names}
    records=[]
    parts={k:[] for k in names}
    for i,(s,h) in enumerate(extra.BANKS.items()):
        folder=root/'fiveBanks'/str(s)
        assert s==extra.SEEDS[i] and digest(folder/'bank.pt')==h
        rec,raw,ids=audit(folder,s,actors)
        np.testing.assert_array_equal(slots[i],ids)
        logs={}
        for key in names:
            path,sha,token,sign=rows[key]
            y=rec['models'][key]
            assert y['sha']==sha
            logs[key]=five_log('original',key,s,y,path,token,folder)
            assert logs[key]['gpu']==extra.CARDS[i]
            confirm(Path(f'five-{key}-{s}.log').read_text().splitlines(),sign)
            parts[key].append(lanes(folder/(key+'.json'),y,raw[key]))
        records.append(dict(**rec,logs=logs))
    report=dict(machine='original',order=names,manifest=STAMP,tasks=list(TASKS),
                slots=37530,trials=102400,devices=extra.CARDS,records=records,
                totals=summary(records,names),multiplier=extra.MULT)
    assert verify(report)==verify(ref)
    return report,{KEYS[k]:indicators(*np.stack(v,axis=1)) for k,v in parts.items()}


def native_points(root,files):
    sheet=dict(gate=native.GATE,training={},totals={},files=files)
    slots=None
    views={}
    previous={}
    for a in AGES:
        f=native.reference(a)
        p=read(f,files)
        assert native.evidence(a)==p
        d,panel,index=native.collect(root,a)
        assert json.loads(json.dumps(d,allow_nan=False))==p
        if slots is None:
            slots=index
        np.testing.assert_array_equal(slots,index)
        for k in ('training','totals'):
            assert not set(sheet[k]).intersection(p[k])
            sheet[k].update(p[k])
        for m in native.ARMS:
            views['native',m,a]=panel[m]
            item=p['training'][native.label(m,a)]
            for field in ('initial','first','pilot','parent','receipt'):
                assert item[field]==previous.setdefault((a>76,m,field),item[field])
    assert len(sheet['training'])==len(set(y['sha'] for y in sheet['training'].values()))==24
    check_slots(slots)
    return sheet,slots,views


def run(root):
    files={native.PRIOR:FILES[native.PRIOR]}
    sheet,slots,raw=native_points(root,files)
    specs=manifests(root,sheet,files)
    report,new=scaled(root,specs,slots,native.evidence(73))
    old,series=control(root,slots,files)
    assert verify(old)==verify(report) and old['gate']==sheet['gate']==native.GATE
    pairs={}
    sig={x['sha'] for x in sheet['totals'].values()}
    for a in AGES:
        sig.add(report['totals'][KEY[NEW,a]]['sha'])
        raw['scaled',NEW,a]=new[NEW,a]
        for m in REF:
            sig.add(old['totals'][PREVIOUS[m,a]]['sha'])
            for k in raw['native',m,a]:
                np.testing.assert_array_equal(raw['native',m,a][k],series['native',m,a][k])
            raw['scaled',m,a]=series['scaled',m,a]
        pairs[str(a)]={m:pair(new[NEW,a],raw['scaled',m,a]) for m in REF}
    assert len(sig)==48
    stats=analyze(raw,slots,old['stats']['supplement'])
    counts=np.asarray(stats['counts'])
    for i,(mode,m,a) in enumerate(ORDER):
        if mode=='native':
            row=sheet['totals'][native.label(m,a)]
        else:
            row=report['totals'][KEY[m,a]] if m==NEW else old['totals'][PREVIOUS[m,a]]
        for j,c in enumerate(('by_task','safety','timeout')):
            assert counts[j,:,i].tolist()==row[c]
    for a in AGES:
        original=native.evidence(a)
        for k in REF:
            for scale,p in [('native',original['pairs']),('scaled',pairs[str(a)])]:
                np.testing.assert_allclose(stats['items'][f'{scale}_{k}_{a}']['pp'],
                                           p[k]['clean']['net']/1024,rtol=0,atol=1.e-10)
    return dict(**report,files=files,gate=sheet['gate'],seal=native.LOCK,
                pairs=pairs,stats=stats)


if __name__=='__main__':
    torch.set_num_threads(2)
    assert len(sys.argv)==2
    print(json.dumps(run(Path(sys.argv[1])),indent=1,allow_nan=False))
