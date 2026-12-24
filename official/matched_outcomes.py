"""Collect the matched factorial and the common-small-scale pair on the existing five banks."""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from development_pairs import estimate
from five_banks import BANKS
from five_development import audit,five_log,summary
from fixed_five import STAMP,TASKS,SEEDS,verify
from global_suite import lanes
from long_panel import indicators
from matched_swap import SNAP,CROSS,make,originals,item
from matched_scales import ARMS
from replica_metric import check_slots
from state_risk import digest

PROOF='a5ab0ee5490f75ecbc5888148c39454ee46ba909cbcd34f50a4ad1c905748b5e'
OFF,PLAIN=ARMS
OP,PO,OS,PS=CROSS
FIELDS=('clean','safety','timeout','by100')


def specification(small):
    pairs=dict(native=(PLAIN,OFF),noise_at_official=(OP,OFF),network_at_plain=(PLAIN,OP),
               network_at_official=(PO,OFF),noise_at_plain=(PLAIN,PO))
    if small:
        pairs.update(network_at_small=(PS,OS),official_to_small=(OS,OFF),plain_to_small=(PS,PLAIN))
    spec={k:{a:1,b:-1} for k,(a,b) in pairs.items()}
    spec.update(interaction={PLAIN:1,PO:-1,OP:-1,OFF:1})
    if small:
        spec.update(change_at_small={PS:1,OS:-1,PLAIN:-1,OFF:1})
    return spec


def pinned(root,small):
    assert digest(SNAP)==PROOF
    snap=json.loads(SNAP.read_bytes())
    assert snap==make(root,False) and snap['n']==9600
    f,meta,states,old=originals(root)
    models={m:(meta[m]['key'],f[m]) for m in ARMS}
    for k in (OP,PO,OS,PS) if small else (OP,PO):
        path,row,_=item(root,k,meta,states)
        assert row==snap['models'][k]
        models[k]=(k,path)
    return models,old,snap


def one(root,bank,models,old,plan):
    folder=root/'fiveBanks'/str(bank)
    assert digest(folder/'bank.pt')==BANKS[bank]
    rec,clean,slots=audit(folder,bank,models)
    idx=SEEDS.index(bank)
    test=verify(old[OFF])[idx]
    assert {k:rec[k] for k in test}==test
    logs={}
    data={}
    for k,(stem,path) in models.items():
        row=rec['models'][k]
        log=PROOF if k in CROSS else old[k]['training'][stem]['log']
        logs[k]=five_log('original',stem,bank,row,path,log,folder)
        if k in CROSS:
            assert logs[k]['gpu']==plan['models'][k]['gpu'][idx]
            assert row['sha']==plan['models'][k]['sha']
        else:
            r=old[k]['records'][idx]
            assert r['logs'][stem]==logs[k] and row==r['models'][stem]
        data[k]=lanes(folder/(stem+'.json'),row,clean[k])
    assert logs[OP]['gpu']==logs[OFF]['gpu'] and logs[PO]['gpu']==logs[PLAIN]['gpu']
    assert (logs[OFF]['gpu']==logs[PLAIN]['gpu'])==(idx==0)
    if OS in logs:
        assert logs[OS]['gpu']==logs[PS]['gpu']==logs[OFF]['gpu']
    return dict(**rec,logs=logs),data,slots


def measure(data,slots,small,reps=5000):
    spec=specification(small)
    assert set(data)==set().union(*[set(v) for v in spec.values()])
    columns={}
    counts={}
    for k,(state,length) in data.items():
        assert state.shape==length.shape==slots.shape
        m=indicators(state,length)
        columns.update({k+'_'+f:m[f] for f in FIELDS})
        counts[k]={f:int(m[f].sum()) for f in FIELDS}
    rules={f'{d}_{f}':{k+'_'+f:w for k,w in spec[d].items()} for d in spec for f in FIELDS}
    res=estimate(columns,slots,rules,reps=reps)
    parts={d:{f:res[d+'_'+f] for f in FIELDS} for d in spec}
    for d in spec:
        assert sum(parts[d][f]['net'] for f in ('clean','safety','timeout'))==0
        for f,row in parts[d].items():
            assert row['net']==sum(z*counts[m][f] for m,z in spec[d].items())
            assert row['net']==sum(row['by_bank'])==sum(row['by_task'])
            if len(spec[d])==2:
                assert row['net']==row['won']-row['lost']
    for f in FIELDS:
        for k in ('net','by_task','by_bank'):
            get=lambda j:np.array(parts[j][f][k])
            for m,n in [('official','plain'),('plain','official')]:
                assert np.array_equal(get('native'),get('noise_at_'+m)+get('network_at_'+n))
            assert np.array_equal(get('interaction'),get('network_at_plain')-get('network_at_official'))
            assert np.array_equal(get('interaction'),get('noise_at_plain')-get('noise_at_official'))
            if small:
                assert np.array_equal(get('network_at_small'),get('native')+get('change_at_small'))
    return counts,parts


def run(root,small):
    models,old,plan=pinned(root,small)
    records,panels,slots=zip(*(one(root,s,models,old,plan) for s in SEEDS))
    slots=np.stack(slots)
    check_slots(slots)
    out=dict(manifest=STAMP,tasks=list(TASKS),order=list(models),records=list(records),
             trials=slots.size,slots=37530,totals=summary(records,list(models)),small=small,
             source=PROOF,bootstrap=5000)
    assert verify(out)==verify(old[OFF])
    data={k:np.stack([r[k] for r in panels],axis=1) for k in models}
    counts,parts=measure(data,slots,small)
    for k in models:
        row=out['totals'][k]
        assert row['success']==counts[k]['clean']
        assert sum(row['safety'])==counts[k]['safety'] and sum(row['timeout'])==counts[k]['timeout']
        if k not in CROSS:
            assert row==old[k]['totals'][models[k][0]]
    assert [counts[k]['clean'] for k in ARMS]==[100963,101105]
    return dict(**out,counts=counts,parts=parts)


if __name__=='__main__':
    torch.set_num_threads(2)
    assert len(sys.argv)==3 and sys.argv[2] in ('factorial','full')
    print(json.dumps(run(Path(sys.argv[1]),sys.argv[2]=='full'),indent=2,allow_nan=False))
