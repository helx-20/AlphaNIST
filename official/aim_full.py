"""Reaudit every rollout file and align the 56 trained policies before pairing."""
from pathlib import Path
import json,sys
import numpy as np
import torch
import aim_panel as native
from aim_effects import analyze,AGES,ORDER,METHODS
from slot_probe import read
from replica_metric import check_slots
assert METHODS==native.ARMS and AGES==native.AGES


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
            views[m,a]=panel[m]
            item=p['training'][native.label(m,a)]
            for field in ('initial','first','pilot','parent','receipt'):
                assert item[field]==previous.setdefault((a>76,m,field),item[field])
    assert len(sheet['training'])==len(set(y['sha'] for y in sheet['training'].values()))==56
    check_slots(slots)
    return sheet,slots,views


def run(root):
    files={'AIM_TRAIN_CN.md':native.LOCK}
    sheet,slots,raw=native_points(root,files)
    ctrl=read(native.HERE/native.PRIOR,files)
    assert sheet['gate']==native.GATE==ctrl['gate']
    assert ctrl['seal']==native.old.LOCK
    for a in AGES:
        prior=native.old.reference(a).name
        q=native.evidence(a)
        assert q['files'][prior]==ctrl['files'][prior]
        files[prior]=q['files'][prior]
        for m in native.REF:
            name=native.label(m,a)
            for k in ('training','totals'):
                assert sheet[k][name]==ctrl[k][name]
    stats=analyze(raw,slots,ctrl['stats'])
    counts=np.asarray(stats['counts'])
    pairs={}
    for i,(m,a) in enumerate(ORDER):
        row=sheet['totals'][native.label(m,a)]
        for j,c in enumerate(('by_task','safety','timeout')):
            assert counts[j,:,i].tolist()==row[c]
    ids=dict(zip(('P','E','G','I','J','K','L'),METHODS,strict=True))
    for a in AGES:
        p=native.evidence(a)['pairs']
        pairs[str(a)]=p
        for m,n in ids.items():
            if n not in native.NEW:
                continue
            for other,d in ids.items():
                key=f'{m}_{other}_{a}'
                if key in stats['items']:
                    left=n+'_'+d
                    right=d+'_'+n
                    net=p[left]['clean']['net'] if left in p else -p[right]['clean']['net']
                    np.testing.assert_allclose(stats['items'][key]['pp'],net/1024.,rtol=0,atol=1.e-10)
    from aim_switch import cells
    return dict(**sheet,seal=native.LOCK,pairs=pairs,stats=stats,switches=cells(raw))


if __name__=='__main__':
    torch.set_num_threads(2)
    assert len(sys.argv)==2
    print(json.dumps(run(Path(sys.argv[1])),indent=1,allow_nan=False))
